#!/usr/bin/env python3
"""The 7.5 m level's upgraded U-Net (master plan, docs/systems/terrain-model.md step 5): AdaGN/FiLM modulation from
global conditions (timestep, regional roughness dial, climate, landform family) in every ResBlock, multi-scale spatial
FiLM injection from drainage and rock-bed planes at every resolution so GroupNorm cannot wash them out, and bottleneck
multi-head self-attention for 1.92 km cliff continuity.

Built clean-room in PyTorch (no EDM2 non-commercial code). Uses FlashAttention (scaled_dot_product_attention) during
CUDA training and an identical 4D einsum path when ane_mode=True for 100 % Apple Neural Engine placement in Core ML.

    build/td-venv/bin/python runtime/tdrt/tools/train/level_net.py --selftest
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SMIN, SMAX = 0.002, 80.0
SPATIAL_IN = 8            # c_in*x, cop0, cop_hp, log_scale, drain, drain_told, beds, beds_told
SP_SLICE = (4, 8)         # [drain, drain_told, beds, beds_told] injected at every resolution
SPATIAL_IN_MESA = 10      # lv30-mesa: + cap_delta, floor_delta (zero-oracle 3x3 s240 plateau-cap & valley-floor envelope)
SP_SLICE_MESA = (4, 10)   # inject cap_delta & floor_delta at every UNet scale via AdaRB.sp FiLM
SPATIAL_IN_HYBRID = 11    # + phys_prior_norm, river_sdf, hydro_told
SP_SLICE_HYBRID = (4, 11) # inject river_sdf & phys_prior at every UNet scale via AdaRB.sp FiLM
COND_DIM = 26             # amount_global, amount_told, climate(3), climate_told, family(19), family_told


class AdaRB(nn.Module):
    """Residual block with AdaGN/FiLM from global embedding `te` and optional spatial FiLM from `sp`."""

    def __init__(self, ci, co, td, sp_ch=0):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ci)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.t = nn.Linear(td, co * 2)
        nn.init.normal_(self.t.weight, std=0.02)
        nn.init.zeros_(self.t.bias)
        self.sp = nn.Conv2d(sp_ch, co * 2, 1) if sp_ch else None
        if self.sp is not None:
            nn.init.normal_(self.sp.weight, std=0.02)
            nn.init.zeros_(self.sp.bias)
        self.n2 = nn.GroupNorm(8, co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        with torch.no_grad():
            self.c2.weight.mul_(0.1)
        nn.init.zeros_(self.c2.bias)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, te, sp=None):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(te).chunk(2, dim=1)
        h = self.n2(h) * (1.0 + s[:, :, None, None]) + b[:, :, None, None]
        if self.sp is not None and sp is not None:
            ss, sb = self.sp(sp).chunk(2, dim=1)
            h = h * (1.0 + ss) + sb
        return self.c2(F.silu(h)) + self.sk(x)


class BottleneckAttn(nn.Module):
    """Multi-head self-attention at the bottleneck (32x32 = 1024 tokens at 256x256).
    ane_mode=False uses PyTorch SDPA (FlashAttention on A100); ane_mode=True uses 4D einsum (100% ANE in Core ML)."""

    def __init__(self, c, heads=8):
        super().__init__()
        self.heads = heads
        self.dh = c // heads
        self.scale = self.dh ** -0.5
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.proj = nn.Conv2d(c, c, 1)
        with torch.no_grad():
            self.proj.weight.mul_(0.1)
        nn.init.zeros_(self.proj.bias)
        self.ane_mode = False
        self.onnx_mode = False

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        if self.onnx_mode:
            # Keep batch dimension symbolic (never int(x.shape[0])) so ONNX exports support dynamic batch B >= 1!
            B = x.shape[0]
            C, H, W = x.shape[1], x.shape[2], x.shape[3]
            q = q.reshape(B, self.heads, self.dh, -1).transpose(-2, -1)
            k = k.reshape(B, self.heads, self.dh, -1).transpose(-2, -1)
            v = v.reshape(B, self.heads, self.dh, -1).transpose(-2, -1)
            attn = F.softmax(torch.matmul(q * self.scale, k.transpose(-2, -1)), dim=-1)
            out = torch.matmul(attn, v).transpose(-2, -1).reshape(B, C, H, W)
        elif self.ane_mode:
            B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
            q = q.reshape(B, self.heads, self.dh, H * W)
            k = k.reshape(B, self.heads, self.dh, H * W)
            v = v.reshape(B, self.heads, self.dh, H * W)
            attn = F.softmax(torch.einsum("bhcn,bhcm->bhnm", q * self.scale, k), dim=-1)
            out = torch.einsum("bhcm,bhnm->bhcn", v, attn).reshape(B, C, H, W)
        else:
            B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
            q = q.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            k = k.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            v = v.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            out = F.scaled_dot_product_attention(q, k, v).transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(out)


class BottleneckDiscHead(nn.Module):
    """Lightweight spectral-normed PatchGAN head on a diffusion model's bottleneck features (DMD2 / SiDA / EASD).
    Reads `h_mid` [B, C, H_bot, W_bot] directly from fake_net's denoiser pass (zero extra UNet forward)."""

    def __init__(self, c_in, hidden=256):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            nn.GroupNorm(8, c_in),
            nn.SiLU(),
            sn(nn.Conv2d(c_in, hidden, 3, padding=1)),
            nn.SiLU(),
            sn(nn.Conv2d(hidden, hidden, 3, padding=1)),
            nn.SiLU(),
            sn(nn.Conv2d(hidden, 1, 1)),
        )

    def forward(self, h_mid):
        return self.net(h_mid)


class MultiScaleDiscHead(nn.Module):
    """H2 Fix: Multi-scale spectral-normed PatchGAN head tapping encoder/mid features at [64x64, 32x32, 16x16]
    (120 m, 240 m, 480 m scales at dx=30 m) directly from fake_net's forward pass (zero extra UNet compute)."""

    def __init__(self, tap_channels, hidden=192):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, c_in),
                nn.SiLU(),
                sn(nn.Conv2d(c_in, hidden, 3, padding=1)),
                nn.SiLU(),
                sn(nn.Conv2d(hidden, hidden, 3, padding=1)),
                nn.SiLU(),
                sn(nn.Conv2d(hidden, 1, 1)),
            )
            for c_in in tap_channels
        ])

    def forward(self, feats):
        return [head(f) for head, f in zip(self.heads, feats)]


class LevelUNet(nn.Module):
    """Conditional terrain U-Net with AdaGN global modulation, multi-scale spatial injection, and bottleneck/multi-scale attention."""

    def __init__(self, cin=SPATIAL_IN, cond_dim=COND_DIM, ch=(48, 96, 192, 384), blocks=(2, 2, 3, 3), td=192,
                 attn=True, attn_levels=None, sp_slice=None):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        assert len(b_list) == len(ch), f"blocks {b_list} must match ch {ch}"
        self.cin, self.cond_dim, self.ch, self.blocks, self.td, self.has_attn = cin, cond_dim, tuple(ch), b_list, td, attn
        self.sp_slice = (SP_SLICE[0], int(cin)) if sp_slice is None else (int(sp_slice[0]), int(sp_slice[1]))
        assert 0 <= self.sp_slice[0] < self.sp_slice[1] <= int(cin), f"invalid sp_slice {self.sp_slice} for cin={cin}"
        self.attn_levels = tuple(attn_levels) if attn_levels is not None else None
        extra_attn = set(self.attn_levels) if self.attn_levels is not None else set()
        bot_attn = ((len(ch) - 1) in extra_attn) if self.attn_levels is not None else bool(attn)
        sp_ch = self.sp_slice[1] - self.sp_slice[0]
        self.temb = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.cemb = nn.Sequential(nn.Linear(cond_dim, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        if self.attn_levels is not None:
            self.down_attn = nn.ModuleList()
            self.up_attn = nn.ModuleList()
        c = ch[0]
        sk = []
        for idx, (co, nb) in enumerate(zip(ch, b_list)):
            self.down.append(nn.ModuleList([AdaRB(c if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            if self.attn_levels is not None:
                self.down_attn.append(BottleneckAttn(co, heads=8) if (idx in extra_attn and idx < len(ch) - 1) else nn.Identity())
            sk.append(co)
            c = co
        self.mid1 = AdaRB(c, c, td, sp_ch=sp_ch)
        self.attn = BottleneckAttn(c, heads=8) if bot_attn else nn.Identity()
        self.mid2 = AdaRB(c, c, td, sp_ch=0)
        for i in reversed(range(len(ch))):
            co, nb = ch[i], b_list[i]
            self.up.append(nn.ModuleList([AdaRB((c + sk[i]) if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            if self.attn_levels is not None:
                self.up_attn.append(BottleneckAttn(co, heads=8) if (i in extra_attn and i < len(ch) - 1) else nn.Identity())
            c = co
        self.out_norm = nn.GroupNorm(8, c)
        self.out = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def set_ane_mode(self, enabled=True):
        for m in self.modules():
            if isinstance(m, BottleneckAttn):
                m.ane_mode = enabled

    def set_onnx_mode(self, enabled=True):
        for m in self.modules():
            if isinstance(m, BottleneckAttn):
                m.onnx_mode = enabled

    def embed(self, t, cond_vec):
        h2 = self.td // 2
        f = torch.exp(-torch.arange(h2, device=t.device, dtype=torch.float32) * (9.2 / h2))
        ang = t.float()[:, None] * f[None, :] * 100.0
        te = self.temb(torch.cat([torch.sin(ang), torch.cos(ang)], 1).to(cond_vec.dtype))
        return te + self.cemb(cond_vec)

    def forward_with_emb(self, x, te, return_mid=False, return_feats=False):
        sp0 = x[:, self.sp_slice[0]:self.sp_slice[1]]
        sps = [sp0]
        for _ in range(len(self.down) - 1):
            sps.append(F.avg_pool2d(sps[-1], 2))
        h = self.inp(x)
        hs = []
        has_extra = self.attn_levels is not None
        for i, bs in enumerate(self.down):
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if has_extra:
                h = self.down_attn[i](h)
            hs.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid2(self.attn(self.mid1(h, te, sps[-1])), te)
        h_mid = h
        for j, bs in enumerate(self.up):
            i = len(self.down) - 1 - j
            if j > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = torch.cat([h, hs[i]], 1)
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if has_extra:
                h = self.up_attn[j](h)
        y = self.out(F.silu(self.out_norm(h)))
        if return_feats:
            # Return last 3 resolution taps: for 5-level [64x64, 32x32, 16x16 (mid)]; for 4-level [128x128, 64x64, 32x32 (mid)]
            n_lvl = len(hs)
            taps = [hs[n_lvl - 3], hs[n_lvl - 2], h_mid] if n_lvl >= 3 else [h_mid]
            return y, taps
        return (y, h_mid) if return_mid else y

    def forward(self, x, t, cond_vec, return_mid=False, return_feats=False):
        return self.forward_with_emb(x, self.embed(t, cond_vec), return_mid=return_mid, return_feats=return_feats)


def expand_spatial_channels_zero_init(sd_old, net_new):
    """Zero-init warm-start expansion from an existing 8-ch LevelUNet checkpoint into a wider cin/sp_slice LevelUNet
    (e.g., 8 -> 11 channels with sp_slice (4,8) -> (4,11)). Guarantees bit-exact Step-0 identity with the base teacher!"""
    clean_old = {k.replace("_orig_mod.", ""): v for k, v in sd_old.items()}
    new_sd = {}
    expanded = 0
    for k, target_t in net_new.state_dict().items():
        if k not in clean_old:
            raise KeyError(f"missing key {k!r} in warm-start checkpoint")
        src = clean_old[k]
        if src.shape == target_t.shape:
            new_sd[k] = src.detach().clone().to(dtype=target_t.dtype)
        elif (k == "inp.weight" or k.endswith(".sp.weight")) and src.ndim == 4 and target_t.ndim == 4:
            if (src.shape[0] != target_t.shape[0] or src.shape[2:] != target_t.shape[2:]
                    or src.shape[1] >= target_t.shape[1]):
                raise ValueError(f"incompatible expansion for {k}: {tuple(src.shape)} -> {tuple(target_t.shape)}")
            w = torch.zeros_like(target_t, device="cpu")
            w[:, :src.shape[1], :, :] = src.detach().cpu().to(dtype=target_t.dtype)
            new_sd[k] = w
            expanded += 1
        else:
            raise ValueError(f"unexpected shape mismatch for {k}: {tuple(src.shape)} vs {tuple(target_t.shape)}")
    return new_sd, expanded


def denoise(net, x, sigma, cond_sp, cond_vec, sd=1.0, return_mid=False, return_feats=False):
    """EDM preconditioned denoiser: x [B, 1, H, W], sigma [B], cond_sp [B, 7, H, W], cond_vec [B, cond_dim]."""
    xf = x.float()
    s = sigma.float().view(-1, 1, 1, 1)
    c_skip = sd ** 2 / (s ** 2 + sd ** 2)
    c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
    c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
    xin = torch.cat([c_in * xf, cond_sp.float()], 1)
    t = torch.log(sigma.float()) / 4.0
    if return_feats:
        f, feats = net(xin, t, cond_vec, return_feats=True)
        return c_skip * xf + c_out * f.float(), feats
    if return_mid:
        f, h_mid = net(xin, t, cond_vec, return_mid=True)
        return c_skip * xf + c_out * f.float(), h_mid
    return c_skip * xf + c_out * net(xin, t, cond_vec).float()


@torch.no_grad()
def sample(net, cond_sp, cond_vec, steps, seed, noise=None, guide=1.0, guide_net=None, amp=False,
           sig_lo=0.4, sig_hi=25.0):
    """Karras Heun sampler. Runs FP32 below sigma<0.25 and bands autoguidance to [sig_lo, sig_hi] matching distillers."""
    dev = cond_sp.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    ts = ((SMAX ** (1 / 7) + torch.arange(steps, dtype=torch.float32) / (steps - 1) * (SMIN ** (1 / 7) - SMAX ** (1 / 7))) ** 7
          if steps > 1 else torch.tensor([SMAX], dtype=torch.float32))
    ts = torch.cat([ts, torch.zeros(1)]).to(dev)
    if noise is None:
        noise = torch.randn((cond_sp.shape[0], 1) + cond_sp.shape[2:], generator=g).to(dev)
    x = noise * ts[0]
    zero_sp = torch.zeros_like(cond_sp) if (guide != 1.0 and guide_net is None) else None
    zero_vec = torch.zeros_like(cond_vec) if (guide != 1.0 and guide_net is None) else None

    def step_fn(xi, ti):
        sig = ti.expand(xi.shape[0])
        t_val = float(ti)
        use_amp = bool(amp and (t_val >= 0.25) and dev.type in ("cuda", "cpu"))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            d = denoise(net, xi, sig, cond_sp, cond_vec).float()
            if guide != 1.0 and (float(sig_lo) <= t_val <= float(sig_hi)):
                if guide_net is not None:
                    u = denoise(guide_net, xi, sig, cond_sp, cond_vec).float()
                else:
                    u = denoise(net, xi, sig, zero_sp, zero_vec).float()
                d = u + guide * (d - u)
        return d

    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        d = (x - step_fn(x, t)) / t
        xn = x + (tn - t) * d
        if tn > 0:
            d2 = (xn - step_fn(xn, tn)) / tn
            xn = x + (tn - t) * (d + d2) / 2.0
        x = xn
    return x


def selftest():
    torch.manual_seed(0)
    net = LevelUNet(ch=(16, 32, 64, 96), blocks=2, td=64, attn=True).eval()
    x = torch.randn(2, SPATIAL_IN, 64, 64)
    t = torch.tensor([0.5, -0.3])
    cv = torch.randn(2, COND_DIM)
    # Put non-zero weights on proj/c2/out to test attention parity meaningfully
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, std=0.05)
        net.set_ane_mode(False)
        y_sdpa = net(x, t, cv)
        net.set_ane_mode(True)
        y_ane = net(x, t, cv)
    diff = float((y_sdpa - y_ane).abs().max())
    assert diff < 1e-4, f"SDPA vs ANE einsum mismatch: {diff}"
    # 2-step gradient check on fresh default net (step 1 moves zero-init out; step 2 flows into all FiLM/spatial/attn params)
    net2 = LevelUNet(ch=(16, 32, 64, 96), blocks=2, td=64, attn=True)
    opt = torch.optim.AdamW(net2.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        y = denoise(net2, torch.randn(2, 1, 64, 64), torch.tensor([1.0, 4.0]), torch.randn(2, 7, 64, 64), cv)
        ((y - torch.randn_like(y)) ** 2).mean().backward()
        opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net2.cemb.parameters()), "cemb got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net2.mid1.sp.parameters()), "spatial FiLM got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net2.attn.qkv.parameters()), "attn got no grad"

    # 3) Zero-init 8 -> 11 spatial channel + multi-scale FiLM expansion parity & gradient test
    net11 = LevelUNet(cin=SPATIAL_IN_HYBRID, cond_dim=COND_DIM, ch=(16, 32, 64, 96), blocks=2, td=64,
                      attn=True, sp_slice=SP_SLICE_HYBRID).eval()
    sd_exp, n_exp = expand_spatial_channels_zero_init(net.state_dict(), net11)
    net11.load_state_dict(sd_exp, strict=True)
    x11 = torch.cat([x, torch.randn(2, 3, 64, 64) * 5.0], dim=1)
    with torch.no_grad():
        net.set_ane_mode(False)
        net11.set_ane_mode(False)
        y8 = net(x, t, cv)
        y11 = net11(x11, t, cv)
        net11.set_ane_mode(True)
        y11_ane = net11(x11, t, cv)
    diff_exp = float((y8 - y11).abs().max())
    diff_11_ane = float((y11 - y11_ane).abs().max())
    assert diff_exp < 1e-5, f"Zero-init 8->11 Step-0 parity broken: {diff_exp}"
    assert diff_11_ane < 1e-4, f"11-ch SDPA vs ANE mismatch: {diff_11_ane}"
    net11.train()
    net11.set_ane_mode(False)
    opt11 = torch.optim.AdamW(net11.parameters(), lr=1e-3)
    opt11.zero_grad()
    y11_tr = denoise(net11, torch.randn(2, 1, 64, 64), torch.tensor([1.0, 4.0]), torch.randn(2, 10, 64, 64), cv)
    ((y11_tr - torch.randn_like(y11_tr)) ** 2).mean().backward()
    assert float(net11.inp.weight.grad[:, 8:11].abs().sum()) > 0, "new inp channels got no grad"
    assert float(net11.mid1.sp.weight.grad[:, 4:7].abs().sum()) > 0, "new mid1.sp FiLM channels got no grad"

    full_p = sum(p.numel() for p in LevelUNet().parameters())
    print(f"selftest ok | sdpa_vs_ane={diff:.2e} | exp8to11_diff={diff_exp:.2e} (expanded={n_exp}) | 11ch_ane={diff_11_ane:.2e} | full_48x3_params={full_p / 1e6:.2f}M")


if __name__ == "__main__":
    selftest()
