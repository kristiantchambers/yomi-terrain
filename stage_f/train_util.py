"""Training habits shared by the AT18-AT20 trainers (9 Oct), as upstream (xandergos/terrain-diffusion: training/loss.py,
its configs' [ema]) and EDM2 (Karras et al. 2024) train: power-function EMA weights, and a learning rate warmed up then
decayed as the square root."""
import copy, math, zlib
import numpy as np
import torch


KEEP_OLD, NEW_RE = 1.0, None   # (train_master --old-keep and --new-names: what a focused round loads, kept())


def kept(name):
    """Whether a place, tile or square is loaded (27 Oct, the owner: "get rid of old squares, why include the old ones the
    model already trained on"): all by default; with KEEP_OLD under 1, every one NEW_RE names (the round's new data) and
    of the rest a KEEP_OLD share fixed by the name's hash, the same at every start (a quarter kept, the owner's choice,
    so the model does not forget the ground it knows)."""
    if KEEP_OLD >= 1.0 or (NEW_RE is not None and NEW_RE.search(name)):
        return True
    return zlib.crc32(name.encode()) % 10000 < KEEP_OLD * 10000


SPEEDS = ("eager", "cudnn", "cl", "compile", "compile_cl")
SPEED = "compile"   # the CUDA setting the trainers use. bench_cuda.py on Colab's A100 (10 Oct), against eager: cudnn 1.00x,
                    # channels-last 0.85x, compile_cl 1.39-1.48x, compile 1.95-2.03x (the 240 m stage 0.385 -> 0.190 s a step at
                    # batch 16, the 30 m 0.709 -> 0.364 at 32), the first loss the same to the last digit under each


def cuda_speed(net, mode=None):
    """On a CUDA GPU, a training step's speed setting (bench_cuda.py measures each): cudnn, cuDNN's autotuner and TF32;
    cl, that and the net channels-last (NHWC, the tensor cores' layout); compile, cudnn and torch.compile; compile_cl,
    cl and torch.compile. Returns (net,
    run): the module (its weights: the optimiser's, the EMAs', the saved state) and what a step calls. Elsewhere (the
    Mac's GPU) or eager: (net, net), as before."""
    mode = mode or SPEED
    if not torch.cuda.is_available() or mode == "eager":
        return net, net
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if mode in ("cl", "compile_cl"):
        net = net.to(memory_format=torch.channels_last)
    return net, (torch.compile(net) if mode.startswith("compile") else net)


def on_device(t, dev, mode=None):
    """A batch tensor on the device, channels-last where the net is (cuda_speed)."""
    t = t.to(dev, non_blocking=True)
    if dev.type == "cuda" and t.dim() == 4 and (mode or SPEED) in ("cl", "compile_cl"):
        t = t.contiguous(memory_format=torch.channels_last)
    return t



def pack_planes(t):
    """A batch tensor (B, C, H, W) sent from a batch maker as its planes that vary within a crop, and those constant over
    every crop as one value a crop (26 Oct: the landform labels' 19 planes and the climate's 4 are such, 23 of a 30 m
    batch's 26 condition planes: about 60 % of its 335 MB, carried through shared memory, pinned and copied to the GPU
    each step). unpack_planes puts it back exactly, on the device."""
    lo, hi = t.amin(dim=(2, 3)), t.amax(dim=(2, 3))
    const = (lo == hi).all(dim=0)
    ci, vi = torch.nonzero(const).flatten(), torch.nonzero(~const).flatten()
    return t[:, vi].contiguous(), vi, lo[:, ci].contiguous(), ci, torch.tensor(t.shape)


def unpack_planes(p, dev, mode=None):
    """pack_planes' batch tensor whole on the device (channels-last where the net is, as on_device)."""
    spatial, vi, vals, ci, shape = p
    b, c, h, w = (int(v) for v in shape)
    out = torch.empty((b, c, h, w), device=dev, dtype=spatial.dtype)
    if vi.numel():
        out[:, vi.to(dev)] = spatial.to(dev, non_blocking=True)
    if ci.numel():
        out[:, ci.to(dev)] = vals.to(dev, non_blocking=True)[:, :, None, None].expand(-1, -1, h, w)
    if dev.type == "cuda" and (mode or SPEED) in ("cl", "compile_cl"):
        out = out.contiguous(memory_format=torch.channels_last)
    return out


def packed_bytes(p):
    return sum(x.numel() * x.element_size() for x in p if torch.is_tensor(x))


class ChunkedQ:
    """A 2-D uint16 array held as compressed chunks in memory and decoded a window at a time (26 Oct: three to four times
    the data in a G4's 176 GB and 235 GB of disk; a 2 m square's heights 8 MB raw): each chunk x chunk block differenced
    along its rows (its first column kept), its bytes shuffled (each byte of the values together) and zlib'd at level 6:
    2.0-2.6 times smaller on the US squares tried (zlib 1 unshuffled 1.7-2.4), a block decoded in about 0.04 ms; a
    window decodes only the blocks it meets. Reads as the array it holds: a[rows, cols] with slices (no steps),
    np.asarray(a), a.shape."""

    # (26 Oct, the owner: "get at least twice as many 2m and 7.5m data": a block's heights told by the plane through each
    # one's three neighbours above and to the left, b - up - left + upleft (its first row and column by one neighbour,
    # its corner as it is), the residuals zigzagged and kept in the fewest bytes each block's need (one, two or four),
    # shuffled and zlib'd: 3.6-3.7x smaller on the held-out squares where the row differences gave 2.6x; decoded exactly
    # by two running sums, along the rows then down the columns)
    _WIDTHS = ((np.uint8, 1), (np.uint16, 2), (np.uint32, 4))

    def __init__(self, a, chunk=128):
        import zlib
        a = np.asarray(a)
        if a.dtype != np.uint16:
            raise ValueError("ChunkedQ holds uint16")
        self.shape, self.chunk, self.dtype, self.ndim = a.shape, chunk, np.dtype(np.uint16), 2
        self.blocks = []
        # (27 Oct, the owner: "Why does it need to take so long just pulling and loading data": the residuals of every block
        # at once, a block's first row and column as they are, the same bytes as block by block; zlib at level 1, 2.4 times
        # faster than 6 for 3 % more bytes (a place 210 -> 88 ms on one core, 57 -> 22 ms a place on 8 threads))
        A = a.astype(np.int32)
        v = A.copy(); v[1:] -= A[:-1]; v[::chunk] = A[::chunk]                 # (down the columns, a block's first row as it is)
        r = v.copy(); r[:, 1:] -= v[:, :-1]; r[:, ::chunk] = v[:, ::chunk]     # (then along the rows: the plane's residual)
        z = ((r << 1) ^ (r >> 31)).astype(np.uint32)   # (zigzag: a small residual of either sign small)
        # (the whole blocks' maxima, widths and shuffled bytes at once, only zlib a block: the loop's numpy calls held
        # Python's lock, a place 104 -> 23 ms on 16 threads only; zlib lets go of it)
        H, W = a.shape
        hb, wb = H // chunk, W // chunk
        whole = {}
        if hb and wb:
            zb = z[:hb * chunk, :wb * chunk].reshape(hb, chunk, wb, chunk).transpose(0, 2, 1, 3)
            tops = zb.max(axis=(2, 3))
            for dt, size in self._WIDTHS:
                sel = np.argwhere((tops < (1 << (8 * size))) & ~np.isin(np.arange(hb * wb).reshape(hb, wb), list(whole)))
                if len(sel):
                    byts = zb[sel[:, 0], sel[:, 1]].astype(dt).view(np.uint8).reshape(len(sel), chunk * chunk, size).transpose(0, 2, 1)
                    for k, (i, j) in enumerate(sel):
                        whole[int(i) * wb + int(j)] = (size, byts[k])
        for bi in range(0, H, chunk):
            row = []
            for bj in range(0, W, chunk):
                key = (bi // chunk) * wb + bj // chunk
                if bi // chunk < hb and bj // chunk < wb:
                    size, byts = whole[key]
                    row.append(((chunk, chunk), size, zlib.compress(byts.tobytes(), 1)))
                    continue
                zb_ = z[bi:bi + chunk, bj:bj + chunk]   # (an edge block, narrower: as it was)
                top = int(zb_.max()) if zb_.size else 0
                dt, size = next((d, s) for d, s in self._WIDTHS if top < 1 << (8 * s))
                row.append((zb_.shape, size, zlib.compress(zb_.astype(dt).view(np.uint8).reshape(-1, size).T.tobytes(), 1)))
            self.blocks.append(row)

    @property
    def nbytes(self):
        return sum(len(z) for row in self.blocks for _, _, z in row)

    def _block(self, i, j):
        import zlib
        shape, size, z = self.blocks[i][j]
        dt = {1: np.uint8, 2: np.uint16, 4: np.uint32}[size]
        u = np.ascontiguousarray(np.frombuffer(zlib.decompress(z), np.uint8).reshape(size, -1).T).view(dt).reshape(shape).astype(np.int32)
        r = (u >> 1) ^ -(u & 1)
        return np.cumsum(np.cumsum(r, axis=1, dtype=np.int32), axis=0, dtype=np.int32).astype(np.uint16)

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        r0, r1, _ = rows.indices(self.shape[0]); c0, c1, _ = cols.indices(self.shape[1])
        out = np.empty((max(0, r1 - r0), max(0, c1 - c0)), np.uint16)
        c = self.chunk
        for bi in range(r0 // c, (r1 - 1) // c + 1 if r1 > r0 else 0):
            for bj in range(c0 // c, (c1 - 1) // c + 1 if c1 > c0 else 0):
                b = self._block(bi, bj)
                ra, rb = max(r0, bi * c), min(r1, bi * c + b.shape[0])
                ca, cb = max(c0, bj * c), min(c1, bj * c + b.shape[1])
                out[ra - r0:rb - r0, ca - c0:cb - c0] = b[ra - bi * c:rb - bi * c, ca - bj * c:cb - bj * c]
        return out

    def astype(self, dtype):
        return self[:, :].astype(dtype)

    def __array__(self, dtype=None, copy=None):
        a = self[:, :]
        return a if dtype is None else a.astype(dtype)

class PowerEma:
    """EDM2's power-function EMA: beta_t = (1 - 1/t)^(gamma + 1), gamma from sigma_rel (the EMA's width relative to the
    run so far; upstream keeps 0.05 and 0.10)."""

    def __init__(self, net, sigma_rel):
        self.gamma = float(np.roots([1, 7, 16 - sigma_rel ** -2, 12 - sigma_rel ** -2]).real.max())
        self.net = copy.deepcopy(net).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, net, step):
        if step <= 0:
            return
        beta = (1 - 1 / step) ** (self.gamma + 1)
        mine, theirs = list(self.net.parameters()), [p.detach() for p in net.parameters()]
        if mine and all(e.device == q.device and e.dtype == q.dtype for e, q in zip(mine, theirs)):
            torch._foreach_lerp_(mine, theirs, 1 - beta)   # (one fused call a step, not one a tensor)
        else:
            for e, q in zip(mine, theirs):
                e.lerp_(q, 1 - beta)
        for e, b in zip(self.net.buffers(), net.buffers()):
            e.copy_(b)


class _BatchStream(torch.utils.data.IterableDataset):
    """Endless batches from make(rng), each worker with its own generator (seed + its index)."""

    def __init__(self, make, seed):
        self.make, self.seed = make, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 1009 * ((info.id + 1) if info else 0))
        while True:
            yield self.make(rng)


def default_workers():
    """Batch makers beside the training: the CPU's cores less two on a cloud VM (Linux: forking is safe there); none on the
    Mac (a fork after its GPU is set up is not safe: one process makes the batches, as before)."""
    import os, sys
    if sys.platform == "darwin":
        return 0
    return max(0, min(12, (os.cpu_count() or 4) - 2))


def mem_available_gb():
    """The memory free for new processes (Linux's MemAvailable), GB; None elsewhere."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        return None
    return None


def workers_for(streams, gb_each=2.5, keep_gb=24.0, most=12):
    """Batch makers a stream when several run beside each other (one a level), by the CPUs and the memory left once the
    data is loaded: each maker holds its batches in flight (prefetch 4: about 0.9 GB of a 30 m or 7.5 m level's) and its
    own copies, gb_each in all; keep_gb kept free. (26 Oct: run 0135 was killed for memory at its start with 36 makers and
    48 compile workers beside 100 GB of data; six a level since, on a VM of 48 CPUs.) 0 on the Mac (default_workers)."""
    import os, sys
    if sys.platform == "darwin":
        return 0
    cpus = os.cpu_count() or 4
    by_cpu = max(2, (cpus - 4) // max(1, streams))
    avail = mem_available_gb()
    by_mem = by_cpu if avail is None else max(2, int((avail - keep_gb) / (gb_each * max(1, streams))))
    return min(most, by_cpu, by_mem)


def _quiet_gc(_):
    """A batch maker's collector off: the data it shares with the trainer is never garbage, and each collection's pass
    over it would write every object's header into the maker's own copy of its page. Also pin to 1 CPU thread per worker."""
    import gc, os
    gc.disable()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def batch_stream(make, seed, workers=None, recycle=2000):
    """Batches from make(rng): in `workers` processes ahead of the GPU (forked, so the data is shared, not copied), or in
    this process when workers is 0. (The batches differ from a one-process run's: each worker draws its own.) The makers
    are made anew every `recycle` batches (26 Oct: forked, each maker's touches of the shared data's objects copied their
    pages into its own memory, 0.5-1.3 GB each after 1,600 steps of 0146 and still rising, about 2 GB of the VM's free
    memory every 1,000 steps); the trainer's objects frozen out of the collector's reach before each fork."""
    import gc
    workers = default_workers() if workers is None else workers
    if workers <= 0:
        rng = np.random.default_rng(seed)
        while True:
            yield make(rng)
    # (pinned on CUDA: a batch's copy to the GPU then runs beside the step, not before it; the 30 m stage's batches are
    # 185 MB, and its steps went at 0.44 s against the GPU's own 0.364 with them copied from pageable memory)
    k = 0
    while True:
        gc.collect()
        gc.freeze()
        loader = torch.utils.data.DataLoader(_BatchStream(make, seed + 7919 * k), batch_size=None, num_workers=workers, prefetch_factor=4,
                                             persistent_workers=False, multiprocessing_context="fork",
                                             pin_memory=torch.cuda.is_available(), worker_init_fn=_quiet_gc)
        it = iter(loader)
        for _ in range(recycle):
            yield next(it)
        if hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
        del it, loader   # (its makers ended: the pages they copied given back)
        k += 1


def device():
    """The training device: CUDA (a cloud GPU: Colab's A100 or H100), else the Mac's GPU (MPS), else the CPU. Autocast
    takes its .type. TRAIN_DEVICE (cpu, cuda, mps) overrides it (a dry run on the CPU beside a training run)."""
    import os
    if os.environ.get("TRAIN_DEVICE"):
        return torch.device(os.environ["TRAIN_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sqrt_lr(lr, seen, warmup, ref):
    """Upstream's SqrtLRScheduler: a linear rise over `warmup` samples, then lr / sqrt(seen / ref) past `ref` samples."""
    return lr / math.sqrt(max(seen / ref, 1)) * min(seen / max(warmup, 1), 1)


def sample_split_sigma(B, n_fine, p_mean, p_std, smin, smax, split_sig, dev, gpu_gen):
    """Static-shape split-precision sigma sampler (100% on GPU, ZERO pile-up spike at split_sig):
    - [:n_fine]: log-uniform on [smin, split_sig) -> strict FP32 (zero 7-bit bf16 fine-detail truncation)
    - [n_fine:]: exact truncated EDM lognormal on [split_sig, smax] -> bf16 Tensor Cores + FlashAttention
    """
    u_lo = torch.rand(n_fine, device=dev, generator=gpu_gen)
    sig_lo = torch.exp(math.log(smin) + u_lo * (math.log(split_sig) - math.log(smin)))
    z_lo = (math.log(split_sig) - p_mean) / p_std
    z_hi = (math.log(smax) - p_mean) / p_std
    cdf_lo = 0.5 * (1.0 + math.erf(z_lo / math.sqrt(2.0)))
    cdf_hi = 0.5 * (1.0 + math.erf(z_hi / math.sqrt(2.0)))
    u_hi = cdf_lo + (cdf_hi - cdf_lo) * torch.rand(B - n_fine, device=dev, generator=gpu_gen).clamp(1e-6, 1.0 - 1e-6)
    z_draw = math.sqrt(2.0) * torch.erfinv((2.0 * u_hi - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    sig_hi = torch.exp(p_mean + p_std * z_draw).clamp(split_sig, smax)
    return torch.cat([sig_lo, sig_hi], dim=0)


def pull_resume_distill(remote, out_dir):
    """Compare local vs Drive distill ckpt.pt progress (ect_done + dmd_done) and pull newer ckpt.pt + meta.json.
    Supports both rclone remotes (`gdrive:...`) and local mounted Google Drive paths (`/content/drive/...`)."""
    if not remote:
        return
    import os, shutil, subprocess
    from pathlib import Path
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ck = out_p / "ckpt.pt"
    drv = out_p / "ckpt.drive.pt"
    is_local = (":" not in str(remote))
    ok_pull = False
    if is_local:
        src = Path(remote) / "ckpt.pt"
        if src.is_file():
            shutil.copy2(src, drv)
            ok_pull = True
    else:
        env = os.environ.copy()
        if "RCLONE_CONFIG" not in env and Path("/content/.rclone.conf").is_file():
            env["RCLONE_CONFIG"] = "/content/.rclone.conf"
        r = subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/ckpt.pt", str(drv)],
                           env=env, capture_output=True, text=True)
        ok_pull = (r.returncode == 0)
    def _prog(p):
        try:
            if not p.exists():
                return -1
            st = torch.load(p, map_location="cpu", weights_only=False)
            return int(st.get("ect_done", 0)) + int(st.get("dmd_done", 0))
        except Exception:
            return -1
    sp, sd = _prog(ck), _prog(drv)
    if ok_pull and sd > sp:
        os.replace(drv, ck)
        for aux in ("meta.json", "best.pt", "student-ect.pt"):
            if is_local:
                saux = Path(remote) / aux
                if saux.is_file():
                    shutil.copy2(saux, out_p / aux)
            else:
                subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/{aux}", str(out_p / aux)],
                               env=env, capture_output=True, text=True)
        print(f"Pulled newer distill ckpt.pt + aux from {remote} (progress {sd} > local {sp})", flush=True)
    elif drv.exists():
        drv.unlink()


def denoise_split_fp32(run_fn, denoise_fn, x, sigma, cond_sp, cond_vec, amp=False, fp32_thresh=0.25,
                       n_fp32=None, return_feats=False):
    """Run EDM denoiser with strict FP32 for sigma < fp32_thresh and bf16 for sigma >= fp32_thresh.
    When `n_fp32` is provided (0 < n_fp32 < B), slices [:n_fp32] (FP32) and [n_fp32:] (bf16) with
    ZERO GPU->CPU syncs and static shapes for torch.compile.
    """
    dev = x.device
    use_amp = bool(amp and dev.type in ("cuda", "cpu"))
    if not use_amp:
        return denoise_fn(run_fn, x, sigma, cond_sp, cond_vec, return_feats=return_feats)

    B = int(x.shape[0])
    if n_fp32 is not None:
        nf = max(0, min(int(n_fp32), B))
        if nf == 0:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
                return denoise_fn(run_fn, x, sigma, cond_sp, cond_vec, return_feats=return_feats)
        if nf == B:
            with torch.autocast(dev.type, enabled=False):
                return denoise_fn(run_fn, x, sigma, cond_sp, cond_vec, return_feats=return_feats)
        with torch.autocast(dev.type, enabled=False):
            out_lo = denoise_fn(run_fn, x[:nf], sigma[:nf], cond_sp[:nf], cond_vec[:nf], return_feats=return_feats)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
            out_hi = denoise_fn(run_fn, x[nf:], sigma[nf:], cond_sp[nf:], cond_vec[nf:], return_feats=return_feats)
        if return_feats:
            y = torch.cat([out_lo[0].float(), out_hi[0].float()], dim=0)
            feats = [torch.cat([a.float(), b.float()], dim=0) for a, b in zip(out_lo[1], out_hi[1])]
            return y, feats
        return torch.cat([out_lo.float(), out_hi.float()], dim=0)

    low = sigma < float(fp32_thresh)
    if not bool(low.any()):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
            return denoise_fn(run_fn, x, sigma, cond_sp, cond_vec, return_feats=return_feats)
    if bool(low.all()):
        with torch.autocast(dev.type, enabled=False):
            return denoise_fn(run_fn, x, sigma, cond_sp, cond_vec, return_feats=return_feats)
    idx_lo = torch.nonzero(low, as_tuple=False).squeeze(1)
    idx_hi = torch.nonzero(~low, as_tuple=False).squeeze(1)
    with torch.autocast(dev.type, enabled=False):
        out_lo = denoise_fn(run_fn, x[idx_lo], sigma[idx_lo], cond_sp[idx_lo], cond_vec[idx_lo], return_feats=return_feats)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
        out_hi = denoise_fn(run_fn, x[idx_hi], sigma[idx_hi], cond_sp[idx_hi], cond_vec[idx_hi], return_feats=return_feats)
    if return_feats:
        y = torch.empty((B,) + tuple(out_lo[0].shape[1:]), device=dev, dtype=torch.float32)
        y[idx_lo] = out_lo[0].float()
        y[idx_hi] = out_hi[0].float()
        feats = []
        for a, b in zip(out_lo[1], out_hi[1]):
            f = torch.empty((B,) + tuple(a.shape[1:]), device=dev, dtype=torch.float32)
            f[idx_lo] = a.float()
            f[idx_hi] = b.float()
            feats.append(f)
        return y, feats
    y = torch.empty((B,) + tuple(out_lo.shape[1:]), device=dev, dtype=torch.float32)
    y[idx_lo] = out_lo.float()
    y[idx_hi] = out_hi.float()
    return y


def sample_distill_sigma(B, s_lo, s_hi, dev, gen, n_fp32=None, split_cut=0.25):
    """Static-shape log-uniform sigma draw with [:n_fp32] strictly in [s_lo, split_cut) and [n_fp32:] in [split_cut, s_hi]."""
    if n_fp32 is None:
        n_fp32 = max(1, B // 4) if s_lo < split_cut < s_hi else 0
    nf = max(0, min(int(n_fp32), B))
    if nf >= B or s_hi < split_cut:
        u = torch.rand(B, generator=gen).to(dev, non_blocking=True)
        hi_cap = min(s_hi, split_cut) if (nf >= B and s_lo < split_cut) else s_hi
        return torch.exp(math.log(s_lo) + u * (math.log(hi_cap) - math.log(s_lo))), B
    if nf <= 0 or not (s_lo < split_cut < s_hi):
        u = torch.rand(B, generator=gen).to(dev, non_blocking=True)
        return torch.exp(math.log(s_lo) + u * (math.log(s_hi) - math.log(s_lo))), 0
    u_lo = torch.rand(nf, generator=gen).to(dev, non_blocking=True)
    u_hi = torch.rand(B - nf, generator=gen).to(dev, non_blocking=True)
    sig_lo = torch.exp(math.log(s_lo) + u_lo * (math.log(split_cut) - math.log(s_lo)))
    sig_hi = torch.exp(math.log(split_cut) + u_hi * (math.log(s_hi) - math.log(split_cut)))
    return torch.cat([sig_lo, sig_hi], dim=0), nf


def sample_student_train(run_s, denoise_fn, y_shape, csp, cv, gen, dev, amp, smax,
                         student_steps=1, mid_sigma=1.8, detach_first=True):
    """1-step or 2-step consistency student forward pass returning (x_gen, x_in_anc, sig_anc)."""
    B = int(y_shape[0])
    z1 = torch.randn(y_shape, generator=gen).to(dev, non_blocking=True)
    s_max = torch.full((B,), float(smax), device=dev)
    x_init = z1 * float(smax)
    use_amp = bool(amp and dev.type in ("cuda", "cpu"))
    if student_steps <= 1:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            x_gen = denoise_fn(run_s, x_init, s_max, csp, cv).float()
        return x_gen, x_init, s_max

    z2 = torch.randn(y_shape, generator=gen).to(dev, non_blocking=True)
    s_mid = torch.full((B,), float(mid_sigma), device=dev)
    if detach_first:
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                x0_1 = denoise_fn(run_s, x_init, s_max, csp, cv).float()
        x_mid = x0_1.detach() + float(mid_sigma) * z2
    else:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            x0_1 = denoise_fn(run_s, x_init, s_max, csp, cv).float()
        x_mid = x0_1 + float(mid_sigma) * z2
    use_amp2 = bool(use_amp and float(mid_sigma) >= 0.25)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp2):
        x_gen = denoise_fn(run_s, x_mid, s_mid, csp, cv).float()
    return x_gen, x_mid, s_mid
