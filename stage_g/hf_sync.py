#!/usr/bin/env python3
"""Private Hugging Face Hub sync + lossless 2D-predictor shard compression for Stage G (`yomi-terrain`).

Provides:
  - Lossless 2D-predictor + byte-shuffle + zlib compression for Stage G `.npy` shard dirs (~6.2 GB for 50k windows).
  - Private-only HF dataset shard push/pull (`k-avery/yomi-terrain-g2-shards`).
  - Private-only HF model checkpoint push/pull with automatic `super_squash_history` + LFS orphan cleanup so
    private account storage never bloats across checkpoints (`k-avery/yomi-terrain-g2-ckpt`).

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/hf_sync.py --selftest
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import tarfile
import tempfile
import threading
import time
import zlib
from pathlib import Path

import numpy as np


def _encode_u16_2d(a: np.ndarray, level: int = 3) -> bytes:
    """Bit-exact lossless modular 2D-plane predictor + zigzag + byte-shuffle + zlib for uint16 [N, H, W]."""
    assert a.dtype == np.uint16 and a.ndim == 3
    a32 = a.astype(np.int32)
    v = a32.copy()
    v[:, 1:, :] = (a32[:, 1:, :] - a32[:, :-1, :]) & 0xFFFF
    r = v.copy()
    r[:, :, 1:] = (v[:, :, 1:] - v[:, :, :-1]) & 0xFFFF
    s16 = r.astype(np.uint16).view(np.int16).astype(np.int32)
    zz = ((s16 << 1) ^ (s16 >> 31)).astype(np.uint16)
    shuf = np.ascontiguousarray(zz.view(np.uint8).reshape(-1, 2).T)
    return zlib.compress(shuf.tobytes(), level=level)


def _decode_u16_2d(blob: bytes, shape: tuple[int, int, int]) -> np.ndarray:
    dec = np.frombuffer(zlib.decompress(blob), np.uint8).reshape(2, -1).T
    zz = np.ascontiguousarray(dec).view(np.uint16).reshape(shape).astype(np.int32)
    s16 = ((zz >> 1) ^ -(zz & 1)).astype(np.int16).view(np.uint16)
    return np.cumsum(np.cumsum(s16.astype(np.uint32), axis=2), axis=1).astype(np.uint16)


def compress_shard(shard_dir: Path, out_file: Path, level: int = 3) -> Path:
    """Compress one packed Stage G shard directory into a lossless `.g2z` tar archive."""
    shard_dir = Path(shard_dir)
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")

    hq = np.load(shard_dir / "h240_q.npy")
    hq_blob = _encode_u16_2d(hq, level=level)
    manifest = {"h240_q_shape": list(hq.shape), "codec": "u16_2d_zz_shuf_zlib"}

    with tarfile.open(tmp, "w") as tf:
        def _add_bytes(name: str, data: bytes):
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        _add_bytes("codec.json", json.dumps(manifest).encode("utf-8"))
        _add_bytes("h240_q.z2d", hq_blob)
        for fname in ("h240_scale.npy", "plan_mean.npy", "plan_spread.npy", "sea_mask.npy", "deep_sea_bits.npy", "meta.json", "pack_summary.json"):
            fp = shard_dir / fname
            if fp.is_file():
                _add_bytes(fname + ".z", zlib.compress(fp.read_bytes(), level=level))

    os.replace(tmp, out_file)
    return out_file


def decompress_shard(archive: Path, out_dir: Path) -> Path:
    """Unpack a `.g2z` shard archive back into standard uncompressed `.npy` files for mmap training."""
    archive = Path(archive)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r") as tf:
        codec = json.loads(tf.extractfile("codec.json").read().decode("utf-8"))
        hq = _decode_u16_2d(tf.extractfile("h240_q.z2d").read(), tuple(codec["h240_q_shape"]))
        np.save(out_dir / "h240_q.npy", hq)
        for m in tf.getmembers():
            if m.name.endswith(".z"):
                raw = zlib.decompress(tf.extractfile(m).read())
                (out_dir / m.name[:-2]).write_bytes(raw)
    return out_dir


def hf_api(token_file: str | None = None):
    from huggingface_hub import HfApi
    tf = token_file or os.environ.get("HF_TOKEN_FILE")
    tok = Path(tf).read_text().strip() if (tf and Path(tf).is_file()) else None
    return HfApi(token=tok)


def ensure_private_repo(api, repo_id: str, repo_type: str):
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if not info.private:
        raise RuntimeError(f"Refusing to push to PUBLIC HF repo: {repo_id}")


def drop_orphans(api, repo_id: str, repo_type: str = "model"):
    """Delete unreferenced LFS objects after squashing history so private storage never grows."""
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True)
        if not info.private:
            return None
        head = {s.lfs.sha256 for s in info.siblings if s.lfs}
        lfs = list(api.list_lfs_files(repo_id=repo_id, repo_type=repo_type))
        orphans = [f for f in lfs if f.file_oid not in head]
        if not orphans or len([f for f in lfs if f.file_oid in head]) != len(head):
            return None
        api.permanently_delete_lfs_files(repo_id, orphans, repo_type=repo_type)
        return len(orphans), sum(f.size for f in orphans)
    except Exception as e:
        print(json.dumps({"hf_drop_orphans_warn": f"{type(e).__name__}: {str(e)[:120]}"}), flush=True)
        return None


def push_shard_hf(shard_dir: Path, repo_id: str, shard_name: str, token_file: str | None = None):
    api = hf_api(token_file)
    ensure_private_repo(api, repo_id, "dataset")
    with tempfile.TemporaryDirectory(prefix="g2z_") as td:
        arc = Path(td) / f"{shard_name}.g2z"
        t0 = time.time()
        compress_shard(shard_dir, arc)
        mb = arc.stat().st_size / (1024 * 1024)
        api.upload_file(
            path_or_fileobj=str(arc),
            path_in_repo=f"shards/{shard_name}.g2z",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add {shard_name} ({mb:.1f} MB)",
        )
        print(json.dumps({"hf_shard_pushed": shard_name, "mb": round(mb, 1), "s": round(time.time() - t0, 1)}), flush=True)


def pull_shards_hf(repo_id: str, out_dir: Path, token_file: str | None = None) -> int:
    from huggingface_hub import hf_hub_download
    api = hf_api(token_file)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith("shards/") and f.endswith(".g2z"))
    pulled = 0
    for f in files:
        sname = Path(f).stem
        sdir = out_dir / sname
        if (sdir / "pack_summary.json").is_file() and (sdir / "h240_q.npy").is_file():
            continue
        t0 = time.time()
        local_arc = hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset", token=api.token)
        decompress_shard(Path(local_arc), sdir)
        pulled += 1
        print(json.dumps({"hf_shard_pulled": sname, "s": round(time.time() - t0, 1)}), flush=True)
    return len(files)


def parse_hf_target(sync_spec: str) -> tuple[str, str] | None:
    """Parse 'hf:<repo_id>/<subpath>' or 'hf:<repo_id>' -> (repo_id, subpath)."""
    if not sync_spec or not sync_spec.startswith("hf:"):
        return None
    rest = sync_spec[3:].strip("/")
    parts = rest.split("/", 2)
    if len(parts) < 2:
        raise ValueError(f"Expected hf:<user>/<repo>[/<subpath>], got: {sync_spec}")
    repo_id = f"{parts[0]}/{parts[1]}"
    sub = parts[2] if len(parts) > 2 else ""
    return repo_id, sub


_LOCK = threading.Lock()


def push_files_hf(out_dir: Path, repo_id: str, subpath: str, names: tuple[str, ...], token_file: str | None = None):
    api = hf_api(token_file)
    ensure_private_repo(api, repo_id, "model")
    out_dir = Path(out_dir)
    stage = out_dir.parent / f".hf_stage_{out_dir.name}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in names:
        src = out_dir / name
        if src.is_file():
            try:
                os.link(src, stage / name)
            except OSError:
                shutil.copy2(src, stage / name)
            count += 1
    if count == 0:
        shutil.rmtree(stage, ignore_errors=True)
        return
    t0 = time.time()
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(stage),
        path_in_repo=subpath or ".",
        commit_message=f"sync {subpath or out_dir.name}",
    )
    try:
        api.super_squash_history(repo_id=repo_id, repo_type="model")
    except Exception:
        pass
    freed = drop_orphans(api, repo_id, "model")
    shutil.rmtree(stage, ignore_errors=True)
    print(
        json.dumps({
            "hf_ckpt_pushed": f"{repo_id}/{subpath}",
            "files": count,
            "s": round(time.time() - t0, 1),
            **({"orphans_freed_gb": round(freed[1] / 2**30, 2)} if freed else {}),
        }),
        flush=True,
    )


def pull_files_hf(repo_id: str, subpath: str, dest_dir: Path, token_file: str | None = None) -> int:
    from huggingface_hub import hf_hub_download
    api = hf_api(token_file)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        all_f = api.list_repo_files(repo_id, repo_type="model")
    except Exception:
        return 0
    pref = (subpath.strip("/") + "/") if subpath.strip("/") else ""
    want = [f for f in all_f if f.startswith(pref) and f[len(pref):] and "/" not in f[len(pref):]]
    for f in want:
        p = hf_hub_download(repo_id=repo_id, filename=f, repo_type="model", token=api.token)
        shutil.copy2(p, dest_dir / Path(f).name)
    return len(want)


def _is_rclone_target(sync_spec: str | None) -> bool:
    return bool(sync_spec and ":" in sync_spec and not sync_spec.startswith("hf:") and not sync_spec.startswith("/"))


def _rclone_env() -> dict:
    env = os.environ.copy()
    if "RCLONE_CONFIG" not in env and Path("/content/.rclone.conf").is_file():
        env["RCLONE_CONFIG"] = "/content/.rclone.conf"
    return env


def sync_files_target(out_dir: Path, sync_spec: str | None, names: tuple[str, ...], wait: bool = False):
    """Unified sync to local dir, rclone remote ('gdrive:yomi-terrain/...'), or 'hf:<user>/<repo>/<subpath>'."""
    if not sync_spec:
        return

    def _run():
        try:
            if _is_rclone_target(sync_spec):
                import subprocess
                stage = Path(out_dir).parent / f".rc_stage_{Path(out_dir).name}"
                shutil.rmtree(stage, ignore_errors=True)
                stage.mkdir(parents=True, exist_ok=True)
                cnt = 0
                for name in names:
                    src = Path(out_dir) / name
                    if src.is_file():
                        try:
                            os.link(src, stage / name)
                        except OSError:
                            shutil.copy2(src, stage / name)
                        cnt += 1
                if cnt:
                    t0 = time.time()
                    r = subprocess.run(
                        ["rclone", "copy", str(stage), sync_spec.rstrip("/"), "--transfers", "4", "--drive-chunk-size", "64M"],
                        env=_rclone_env(), capture_output=True, text=True,
                    )
                    if r.returncode != 0:
                        raise RuntimeError(r.stderr.strip()[-200:])
                    print(json.dumps({"drive_synced": sync_spec, "files": cnt, "s": round(time.time() - t0, 1)}), flush=True)
                shutil.rmtree(stage, ignore_errors=True)
                return
            hf = parse_hf_target(sync_spec)
            if hf is not None:
                push_files_hf(out_dir, hf[0], hf[1], names)
            else:
                dst_dir = Path(sync_spec)
                dst_dir.mkdir(parents=True, exist_ok=True)
                for name in names:
                    src = out_dir / name
                    if src.is_file():
                        tmp = dst_dir / (name + ".tmp")
                        shutil.copy2(src, tmp)
                        os.replace(tmp, dst_dir / name)
        except Exception as e:
            print(json.dumps({"sync_err": f"{type(e).__name__}: {str(e)[:200]}"}), flush=True)

    if wait:
        with _LOCK:
            _run()
        return
    if not _LOCK.acquire(blocking=False):
        # Coalesce instead of silently dropping: wait in background thread behind _LOCK
        def _bg_wait():
            with _LOCK:
                _run()
        threading.Thread(target=_bg_wait, daemon=True).start()
        return

    def _bg():
        try:
            _run()
        finally:
            _LOCK.release()

    threading.Thread(target=_bg, daemon=True).start()


def pull_resume_target(sync_spec: str | None, dest_dir: Path, names: tuple[str, ...]) -> int:
    if not sync_spec:
        return 0
    if _is_rclone_target(sync_spec):
        import subprocess
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["rclone", "copy", sync_spec.rstrip("/"), str(dest_dir), "--transfers", "4", "--drive-chunk-size", "64M"],
            env=_rclone_env(), capture_output=True, text=True,
        )
        return sum(1 for fn in names if (dest_dir / fn).is_file()) if r.returncode == 0 else 0
    hf = parse_hf_target(sync_spec)
    if hf is not None:
        return pull_files_hf(hf[0], hf[1], dest_dir)
    src_dir = Path(sync_spec)
    n = 0
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fn in names:
        sp = src_dir / fn
        if sp.is_file():
            shutil.copy2(sp, dest_dir / fn)
            n += 1
    return n


def selftest():
    with tempfile.TemporaryDirectory(prefix="g2_hfsync_test_") as td:
        td_p = Path(td)
        s0 = td_p / "s0"
        s0.mkdir()
        rng = np.random.default_rng(1)
        hq = np.clip(np.cumsum(rng.integers(-5, 6, size=(8, 320, 320)), axis=2) + 30000, 0, 65535).astype(np.uint16)
        np.save(s0 / "h240_q.npy", hq)
        np.save(s0 / "h240_scale.npy", np.ones((8, 2), np.float32))
        np.save(s0 / "plan_mean.npy", np.zeros((8, 40, 40), np.float32))
        np.save(s0 / "plan_spread.npy", np.ones((8, 40, 40), np.float32))
        np.save(s0 / "sea_mask.npy", np.zeros((8, 40, 40), np.float16))
        np.save(s0 / "deep_sea_bits.npy", np.zeros((8, 12800), np.uint8))
        (s0 / "meta.json").write_text("[]\n")
        (s0 / "pack_summary.json").write_text('{"n_windows": 8}\n')

        arc = td_p / "s0.g2z"
        compress_shard(s0, arc)
        s1 = td_p / "s1"
        decompress_shard(arc, s1)
        hq1 = np.load(s1 / "h240_q.npy")
        assert np.array_equal(hq, hq1), "Lossless round-trip failed!"
        print(f"hf_sync selftest OK! raw={hq.nbytes/1e3:.0f}KB -> arc={arc.stat().st_size/1e3:.0f}KB (bit-exact)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pull-shards", default="", help="HF dataset repo id (e.g. k-avery/yomi-terrain-g2-shards)")
    ap.add_argument("--pull-ckpt", default="", help="hf:<user>/<repo>/<subpath>")
    ap.add_argument("--dest", default="")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.pull_shards:
        n = pull_shards_hf(a.pull_shards, Path(a.dest))
        print(f"Ready {n} shards in {a.dest}", flush=True)
    elif a.pull_ckpt:
        hf = parse_hf_target(a.pull_ckpt)
        n = pull_files_hf(hf[0], hf[1], Path(a.dest))
        print(f"Pulled {n} files to {a.dest}", flush=True)


if __name__ == "__main__":
    main()
