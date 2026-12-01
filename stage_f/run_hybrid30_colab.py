#!/usr/bin/env python3
"""One-command Colab A100 launcher for the Hybrid Physics x Neural 30m Pilot (`docs/training_recipe.md` Sec 4.3b).

Stages only commercial-clean `lv30` shards + karst + USGS 3DEP v2 from mounted Google Drive,
recomputes v4.2 `hybrid_hydro` caches (`phys_res.npy` + `riv_dist.npy`), caches the tarball back to
Drive for instant future VM rotations, and launches `stage_f/lv30_train.py` with live log + checkpoint sync.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "stage_f"))

import hygiene as HYG  # noqa: E402

DRIVE = Path("/content/drive/MyDrive")
PILGRIM_LV30 = DRIVE / "pilgrim-terrain-train/build/td-train/lv30"
KARST_TAR = DRIVE / "pilgrim-terrain-train/build/td-train/karst-packs/lv30_karst_pure.tar"
USGS_V2_TAR = DRIVE / "yomi-terrain/v2_data/lv30_3dep_hybrid_v2.tar"
CACHE_V1_TAR = DRIVE / "yomi-terrain/v2_data/lv30_hybrid_cache_existing.tar"
INIT_DIR_DRIVE = DRIVE / "yomi-terrain/tier_b/lv30_v5_from_old175k/teacher_cache"
PUSH_DIR_DRIVE = DRIVE / "yomi-terrain/tier_b/lv30_hybrid_pilot/teacher"

DATA_DIR = Path("/content/lv30_hybrid_data")
INIT_DIR = Path("/content/lv30_init")
OUT_DIR = Path("/content/lv30_hybrid_out")
FIXTURE_DST = REPO / "build/stage_f_fixtures/exam30_windows.npz"


def _unpack_archive(tar_path: Path, dst_dir: Path) -> None:
    """Safely extract tar/tar.gz archive into dst_dir."""
    mode = "r:gz" if tar_path.name.endswith(".gz") else "r:"
    with tarfile.open(tar_path, mode) as tf:
        members = [m for m in tf.getmembers() if not m.name.startswith("/") and ".." not in Path(m.name).parts]
        tf.extractall(dst_dir, members=members)


def _normalize_shards(root: Path) -> list[Path]:
    """Lift nested `lv30-*` dirs directly under `root` and purge any non-clean shard directories."""
    for p in list(root.rglob("lv30-*")):
        if not p.is_dir():
            continue
        if not (p / "res0.npy").is_file() or not (p / "meta.json").is_file():
            continue
        if not HYG.is_clean_name(p.name):
            shutil.rmtree(p, ignore_errors=True)
            continue
        if p.parent != root:
            target = root / p.name
            if not target.exists():
                shutil.move(str(p), str(target))
    shards = sorted(
        d for d in root.glob("lv30-*")
        if d.is_dir() and (d / "res0.npy").is_file() and (d / "meta.json").is_file() and HYG.is_clean_name(d.name)
    )
    return shards


def _save_cache_tar(data_dir: Path, tar_dst: Path) -> None:
    """Archive all shard `phys_res.npy` and `riv_dist.npy` files atomically to Drive."""
    tar_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = Path(f"/content/{tar_dst.name}.tmp")
    count = 0
    with tarfile.open(tmp_tar, "w") as tf:
        for d in sorted(data_dir.glob("lv30-*")):
            for fn in ("phys_res.npy", "riv_dist.npy"):
                p = d / fn
                if p.is_file():
                    tf.add(p, arcname=f"{d.name}/{fn}")
                    count += 1
    drive_tmp = tar_dst.with_name(f".tmp.{tar_dst.name}")
    shutil.copy2(tmp_tar, drive_tmp)
    os.replace(drive_tmp, tar_dst)
    tmp_tar.unlink(missing_ok=True)
    print(f"Saved v4.2 hybrid cache archive ({count} files) -> {tar_dst}", flush=True)


def _run_and_tee(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    """Stream subprocess output to stdout and append to mounted Drive train.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    with log_path.open("a", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    return proc.wait()


def main() -> int:
    t0 = time.time()
    if not DRIVE.is_dir():
        raise SystemExit(f"Google Drive not mounted at {DRIVE}. Run drive.mount('/content/drive') first.")

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    if smi.returncode != 0 or not smi.stdout.strip():
        raise SystemExit("No CUDA GPU detected via nvidia-smi.")
    print(f"GPU: {smi.stdout.strip()}", flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INIT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURE_DST.parent.mkdir(parents=True, exist_ok=True)
    PUSH_DIR_DRIVE.mkdir(parents=True, exist_ok=True)

    existing_shards = _normalize_shards(DATA_DIR)
    if len(existing_shards) < 100:
        archives: list[Path] = []
        for sub in ("lidar", "cop"):
            src_dir = PILGRIM_LV30 / sub
            if not src_dir.is_dir():
                raise SystemExit(f"Missing Drive shard dir: {src_dir}")
            for p in sorted(src_dir.iterdir()):
                if (p.name.endswith(".tar") or p.name.endswith(".tar.gz")) and HYG.is_clean_name(p.name):
                    archives.append(p)
        if KARST_TAR.is_file():
            archives.append(KARST_TAR)
        if USGS_V2_TAR.is_file():
            archives.append(USGS_V2_TAR)
        print(f"Unpacking {len(archives)} commercial-clean shard archives into {DATA_DIR}...", flush=True)
        for idx, arc in enumerate(archives, 1):
            _unpack_archive(arc, DATA_DIR)
            if idx % 40 == 0 or idx == len(archives):
                print(f"  unpacked {idx}/{len(archives)} archives ({time.time() - t0:.1f}s)", flush=True)
        existing_shards = _normalize_shards(DATA_DIR)

    print(f"Clean lv30 shards ready: {len(existing_shards)}", flush=True)
    if not existing_shards:
        raise SystemExit(f"No clean lv30-* shards found in {DATA_DIR}")

    fixture_src = PILGRIM_LV30 / "exam30_windows.npz"
    if not FIXTURE_DST.is_file():
        if not fixture_src.is_file():
            raise SystemExit(f"Missing exam fixture: {fixture_src}")
        shutil.copy2(fixture_src, FIXTURE_DST)

    for fn in ("teacher-175k-ema0.1.pt", "meta.json"):
        dst = INIT_DIR / fn
        if not dst.is_file():
            src = INIT_DIR_DRIVE / fn
            if not src.is_file():
                raise SystemExit(f"Missing warm-start file: {src}")
            shutil.copy2(src, dst)

    cache_marker = DATA_DIR / ".v1_cache_restored"
    if CACHE_V1_TAR.is_file() and not cache_marker.is_file():
        print(f"Restoring fast v1 (240m->60m) cache from {CACHE_V1_TAR}...", flush=True)
        # Purge any partial stale phys_res.npy before extracting the verified v1 cache archive
        for p in DATA_DIR.glob("lv30-*/phys_res.npy"):
            p.unlink(missing_ok=True)
        for p in DATA_DIR.glob("lv30-*/riv_dist.npy"):
            p.unlink(missing_ok=True)
        subprocess.run(["tar", "-xf", str(CACHE_V1_TAR), "-C", str(DATA_DIR)], check=True)
        if USGS_V2_TAR.is_file():
            print(f"Refreshing cached USGS 3DEP v2 shards from {USGS_V2_TAR}...", flush=True)
            _unpack_archive(USGS_V2_TAR, DATA_DIR)
            _normalize_shards(DATA_DIR)
        cache_marker.write_text("ok\n")
    print("Filling any remaining uncached shards with fast v1 (240m->60m) prior...", flush=True)
    subprocess.run([sys.executable, "-u", str(REPO / "stage_f/precompute_hybrid_cache.py"),
                    "--packs", str(DATA_DIR / "lv30-*"), "--workers", "8"], check=True)

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable, "-u", str(REPO / "stage_f/lv30_train.py"),
        "--packs", str(DATA_DIR / "lv30-*"),
        "--out", str(OUT_DIR),
        "--hybrid-hydro",
        "--warm-start-expand",
        "--init-from", str(INIT_DIR / "teacher-175k-ema0.1.pt"),
        "--init-meta", str(INIT_DIR / "meta.json"),
        "--steps", "10000",
        "--batch", "64",
        "--lr", "1.5e-4",
        "--warmup", "500",
        "--lr-ref", "10000",
        "--family-balance", "0.80",
        "--scarce-share", "0.25",
        "--fine-sigma-prob", "0.35",
        "--blur-prob", "0.12",
        "--hydro-drop", "0.25",
        "--river-w", "0.15",
        "--struct-w", "0.0",
        "--exam-every", "5000",
        "--exam-steps", "36",
        "--ckpt-every", "2500",
        "--milestone-every", "5000",
        "--minutes", "180.0",
        "--workers", "8",
        "--speed", "compile",
        "--amp",
        "--push", str(PUSH_DIR_DRIVE),
    ]
    if (PUSH_DIR_DRIVE / "ckpt.pt").is_file() or (OUT_DIR / "ckpt.pt").is_file():
        cmd.append("--resume")

    print("Launching Hybrid 30m Pilot (Recipe Sec 4.3b):\n  " + " ".join(cmd), flush=True)
    return _run_and_tee(cmd, PUSH_DIR_DRIVE / "train.log", env)


if __name__ == "__main__":
    raise SystemExit(main())
