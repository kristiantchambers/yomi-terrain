#!/usr/bin/env python3
"""Assemble and verify versioned Yomi-Terrain SDK + Neural Model bundles (`runtime/package_release.py`).

Stages `build/releases/yomi-terrain-v<VERSION>/` using macOS APFS copy-on-write clones (`cp -c`)
so full neural + C++17 native releases consume ~0 MB of extra physical disk space while producing:
  - `include/`       : `yomi_runtime.h`, `yomi_caves.h`, `yomi_physics.h`
  - `lib/`           : `libyomi_runtime.dylib`, `libyomi_caves.dylib`, `libyomi_physics.dylib` (`@rpath`)
  - `models/`        : Pilgrim-compatible `stage-g-240m`, `lv30`, `lv75`, `lv-walk` (100% ANE + MLX + ONNX)
  - `pilgrim-env.json`: Ready-to-consume environment map + `package_sha256` ground-cache identity
  - `manifest.json`  : Version, ABI, git commit, provenance, and per-file byte/SHA-256 ledger
  - `SHA256SUMS`     : Standard checksum file verified by `--verify`

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u runtime/package_release.py
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u runtime/package_release.py --verify
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills",
    "basin_and_range", "sandstone_pillars", "badlands", "volcanic_islands",
    "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills",
    "plains", "start_valley",
]


def read_version() -> str:
    return (REPO / "VERSION").read_text(encoding="utf-8").strip()


def git_head_info() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip())
    return {"commit": commit, "short_commit": commit[:7], "branch": branch, "dirty": dirty}


def clone_file(src: Path, dst: Path) -> None:
    """APFS copy-on-write clone (`cp -c`) on macOS; falls back to `shutil.copy2` elsewhere."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if sys.platform == "darwin":
        r = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if r.returncode == 0:
            return
    shutil.copy2(src, dst)


def clone_tree(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing required source directory: {src_dir}")
    for root, _, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            clone_file(Path(root) / fname, dst_dir / rel / fname)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_native_libs(version: str) -> dict[str, Path]:
    from runtime.engine import BUILD_LIB as RT_LIB, load_runtime_lib
    from volumetric.caves.engine import LIB_PATH as CAVES_LIB
    from physics.engine import BUILD_LIB as PHYS_LIB, load_lib as load_phys_lib

    load_runtime_lib(force_rebuild=True)
    load_phys_lib(force_rebuild=True)

    caves_src = REPO / "volumetric" / "caves" / "native" / "yomi_caves.cpp"
    CAVES_LIB.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "clang++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
            "-Wl,-install_name,@rpath/libyomi_caves.dylib",
            "-current_version", version, "-compatibility_version", "0.1.0",
            "-o", str(CAVES_LIB), str(caves_src),
        ],
        check=True,
    )
    return {
        "libyomi_runtime.dylib": RT_LIB,
        "libyomi_caves.dylib": CAVES_LIB,
        "libyomi_physics.dylib": PHYS_LIB,
    }


def write_stage_g_manifest(g2_src: Path, dst_dir: Path) -> None:
    report = json.loads((g2_src / "g2_export_report.json").read_text(encoding="utf-8"))
    meta = report["ckpt_info"]["meta"]
    scale = meta["scale"]
    stage_g_json = {
        "arch": "LevelG2UNet-v3-dyn",
        "recipe": "phys960_g2_v3_dyn_ane",
        "source": "yomi-terrain build/exports_out/g2_teacher_dyn (100% ANE 1106/1106 ops)",
        "dx": 240.0,
        "plan_dx": float(meta["plan_dx"]),
        "coarse_factor": int(meta["coarse_factor"]),
        "spatial_in": int(meta["spatial_in"]),
        "out_ch": int(meta["out_ch"]),
        "cond_dim": int(meta["cond_dim"]),
        "td": int(meta["td"]),
        "hp_cells": float(meta["hp_cells"]),
        "band_cells": float(meta["band_cells"]),
        "s_floor": float(meta["s_floor"]),
        "h0": 150.0,
        "hp_div": 60.0,
        "mask_smooth_sigma": 1.5,
        "a0": float(scale["a0"]),
        "beta": float(scale["beta"]),
        "y_scale": float(scale["y_scale"]),
        "blur_c1": float(scale["blur_c1"]),
        "blur_c2": float(scale["blur_c2"]),
        "steps": 8,
        "guide": float(report["guide"]),
        "sig_lo": 0.4,
        "sig_hi": 25.0,
        "smax": 80.0,
        "smin": 0.002,
        "source_is_lidar": 0.0,
        "input": "x",
        "t_input": "t_sincos",
        "cond_input": "cond_vec",
        "output": "out",
        "ane_model": "g2_dyn_ane.mlmodelc",
        "guide_ane_model": "g2_guide_dyn_ane.mlmodelc",
        "families": FAMILIES,
    }
    (dst_dir / "stage_g.json").write_text(json.dumps(stage_g_json, indent=2) + "\n", encoding="utf-8")


def assemble_release(out_root: Path | None = None) -> Path:
    version = read_version()
    releases_dir = out_root or (REPO / "build" / "releases")
    pkg_dir = releases_dir / f"yomi-terrain-v{version}"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Version, CMakeLists.txt & C/C++ headers
    clone_file(REPO / "VERSION", pkg_dir / "VERSION")
    clone_file(REPO / "CMakeLists.txt", pkg_dir / "CMakeLists.txt")
    headers = {
        "yomi_runtime.h": REPO / "runtime" / "native" / "yomi_runtime.h",
        "yomi_hermite.h": REPO / "runtime" / "native" / "yomi_hermite.h",
        "yomi_construction_contour.h": REPO / "runtime" / "native" / "yomi_construction_contour.h",
        "yomi_dual_block.h": REPO / "runtime" / "native" / "yomi_dual_block.h",
        "yomi_dual_refine.h": REPO / "runtime" / "native" / "yomi_dual_refine.h",
        "yomi_dual_crossing_cache.h": REPO / "runtime" / "native" / "yomi_dual_crossing_cache.h",
        "yomi_caves.h": REPO / "volumetric" / "caves" / "native" / "yomi_caves.h",
        "yomi_physics.h": REPO / "physics" / "native" / "yomi_physics.h",
    }
    for name, src in headers.items():
        clone_file(src, pkg_dir / "include" / name)

    # 2. Native C++17 gameplay dylibs
    libs = build_native_libs(version)
    for name, src in libs.items():
        clone_file(src, pkg_dir / "lib" / name)

    # 3. Pilgrim-ready 100% ANE + MLX + ONNX neural model bundles
    g2_src = REPO / "build" / "exports_out" / "g2_teacher_dyn"
    clone_tree(g2_src, pkg_dir / "models" / "stage-g-240m")
    write_stage_g_manifest(g2_src, pkg_dir / "models" / "stage-g-240m")

    model_map = {
        "lv30": REPO / "build" / "exports" / "lv30_v5_polish_g2500_ane",
        "lv75": REPO / "build" / "exports" / "lv75_v5_onpolicy_s1_ane",
        "lv-walk": REPO / "build" / "exports" / "lv_walk_v5_onpolicy_s1_ane",
    }
    for slot, src_dir in model_map.items():
        clone_tree(src_dir, pkg_dir / "models" / slot)

    # 4. Compute deterministic per-file SHA-256 ledger & aggregate ground-cache identity
    file_entries = []
    agg = hashlib.sha256()
    agg.update(f"yomi-terrain:{version}\n".encode("utf-8"))
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        if rel in ("manifest.json", "pilgrim-env.json", "SHA256SUMS"):
            continue
        digest = sha256_file(p)
        size = p.stat().st_size
        file_entries.append({"path": rel, "bytes": size, "sha256": digest})
        agg.update(f"{rel}:{size}:{digest}\n".encode("utf-8"))
    package_sha256 = agg.hexdigest()

    # 5. Pilgrim environment & integration descriptor
    pilgrim_env = {
        "schema": "yomi.terrain.pilgrim_package.v1",
        "package_name": "yomi-terrain",
        "version": version,
        "abi_version": 2,
        "package_sha256": package_sha256,
        "paths_relative_to_package": {
            "include_dir": "include",
            "lib_dir": "lib",
            "runtime_dylib": "lib/libyomi_runtime.dylib",
            "caves_dylib": "lib/libyomi_caves.dylib",
            "physics_dylib": "lib/libyomi_physics.dylib",
            "stage_g_240m": "models/stage-g-240m",
            "lv30": "models/lv30",
            "lv75": "models/lv75",
            "lv_walk": "models/lv-walk",
        },
        "pilgrim_launch_env": {
            "TDRT_STAGE_G_240": "models/stage-g-240m",
            "YOMI_TD_LAND_FIX": "models/lv30",
            "YOMI_TD_WALL_FIX": "models/lv75",
            "YOMI_TD_WALK_FIX": "models/lv-walk",
            "YOMI_TERRAIN_RUNTIME": "lib/libyomi_runtime.dylib",
            "YOMI_CAVES_RUNTIME": "lib/libyomi_caves.dylib",
            "YOMI_PHYSICS_RUNTIME": "lib/libyomi_physics.dylib",
        },
    }
    (pkg_dir / "pilgrim-env.json").write_text(json.dumps(pilgrim_env, indent=2) + "\n", encoding="utf-8")

    # 6. Full release manifest + SHA256SUMS
    total_bytes = sum(e["bytes"] for e in file_entries)
    manifest = {
        "schema": "yomi.terrain.release.v1",
        "name": "yomi-terrain",
        "version": version,
        "abi_version": 2,
        "package_sha256": package_sha256,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_head_info(),
        "platform": sys.platform,
        "total_files": len(file_entries),
        "total_bytes": total_bytes,
        "components": {
            "native_sdk": {
                "abi_version": 2,
                "headers": list(headers.keys()),
                "libraries": list(libs.keys()),
                "max_worker_threads": 6,
                "gpu_usage_pct": 0.0,
            },
            "models": {
                "stage-g-240m": {"arch": "LevelG2UNet-v3-dyn", "dx_m": 240.0, "ane_ops_pct": 100.0, "ms_median": 23.6},
                "lv30": {"weights": "lv30_v5_polish/student-g2500.pt", "dx_m": 30.0, "steps": 1, "ane_ops_pct": 100.0, "ms_median": 19.1},
                "lv75": {"weights": "lv75_v5_onpolicy/student-g1500.pt", "dx_m": 7.5, "steps": 1, "ane_ops_pct": 100.0, "ms_median": 22.0},
                "lv-walk": {"weights": "lv_walk_v5_onpolicy/student-g1900.pt", "dx_m": [1.875, 0.46875], "steps": 1, "ane_ops_pct": 100.0, "ms_median": 27.6},
            },
        },
        "files": file_entries,
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    checksum_lines = [f"{e['sha256']}  {e['path']}" for e in file_entries]
    for meta_name in ("pilgrim-env.json", "manifest.json"):
        checksum_lines.append(f"{sha256_file(pkg_dir / meta_name)}  {meta_name}")
    (pkg_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    latest_link = releases_dir / "latest"
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    latest_link.symlink_to(pkg_dir.name)
    return pkg_dir


def verify_release(pkg_dir: Path) -> dict:
    expected_version = read_version()
    manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == expected_version, f"Version mismatch: {manifest['version']} != {expected_version}"
    assert manifest["abi_version"] == 2

    # 1. Verify every SHA-256 entry in SHA256SUMS
    sums_lines = [ln.strip() for ln in (pkg_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in sums_lines:
        expected_hash, rel_path = ln.split("  ", 1)
        actual_hash = sha256_file(pkg_dir / rel_path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"Checksum mismatch on {rel_path}: {actual_hash} != {expected_hash}")

    # 2. Verify dylib load, @rpath install_name, ABI symbols, and Dual Contouring smoke call
    rt_path = pkg_dir / "lib" / "libyomi_runtime.dylib"
    caves_path = pkg_dir / "lib" / "libyomi_caves.dylib"
    phys_path = pkg_dir / "lib" / "libyomi_physics.dylib"
    for dylib in (rt_path, caves_path, phys_path):
        ot = subprocess.check_output(["otool", "-D", str(dylib)], text=True)
        if f"@rpath/{dylib.name}" not in ot:
            raise RuntimeError(f"Missing @rpath install_name in {dylib}: {ot}")
        ctypes.CDLL(str(dylib))

    rt = ctypes.CDLL(str(rt_path))
    rt.yomi_rt_version.restype = ctypes.c_char_p
    rt.yomi_rt_abi_version.restype = ctypes.c_int32
    rt.yomi_rt_dual_contour.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_float, ctypes.c_double, ctypes.c_int32,
    ]
    rt.yomi_rt_dual_contour.restype = ctypes.c_void_p
    rt.yomi_rt_mesh_num_faces.argtypes = [ctypes.c_void_p]
    rt.yomi_rt_mesh_num_faces.restype = ctypes.c_int32
    rt.yomi_rt_mesh_free.argtypes = [ctypes.c_void_p]

    ver_str = rt.yomi_rt_version().decode("utf-8")
    abi_ver = int(rt.yomi_rt_abi_version())
    assert ver_str == expected_version, f"C ABI version mismatch: {ver_str} != {expected_version}"
    assert abi_ver == 2, f"C ABI int mismatch: {abi_ver}"

    # Quick 16^3 sphere Dual Contouring smoke test against staged dylib
    g = np.linspace(-4.0, 4.0, 16, dtype=np.float32)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    phi = np.ascontiguousarray((np.sqrt(X * X + Y * Y + Z * Z) - 2.5).astype(np.float32))
    mh = rt.yomi_rt_dual_contour(
        phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        16, 16, 16, 0.0, 0.0, 0.0, 0.5, 0.0, 0.05, 1,
    )
    n_faces = int(rt.yomi_rt_mesh_num_faces(mh))
    rt.yomi_rt_mesh_free(mh)
    assert n_faces > 100, f"Unexpected Dual Contouring smoke face count: {n_faces}"

    # 3. Verify Pilgrim model bundle contracts
    assert (pkg_dir / "models" / "stage-g-240m" / "stage_g.json").is_file()
    assert (pkg_dir / "models" / "stage-g-240m" / "g2_dyn_ane.mlmodelc").is_dir()
    for slot in ("lv30", "lv75", "lv-walk"):
        lvl = json.loads((pkg_dir / "models" / slot / "level.json").read_text(encoding="utf-8"))
        assert lvl["arch"] == "LevelUNet-v2" and lvl["steps"] == 1
        assert (pkg_dir / "models" / slot / "level_ane_s1.mlmodelc").is_dir()
        assert (pkg_dir / "models" / slot / "level_model.safetensors").is_file()
        assert (pkg_dir / "models" / slot / "level_s1.onnx").is_file()

    return {
        "ok": True,
        "package_dir": str(pkg_dir),
        "version": ver_str,
        "abi_version": abi_ver,
        "package_sha256": manifest["package_sha256"],
        "verified_files": len(sums_lines),
        "total_mb": round(manifest["total_bytes"] / (1024 * 1024), 2),
        "dc_smoke_faces": n_faces,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Verify existing build/releases/latest without rebuilding")
    ap.add_argument("--out-root", type=Path, default=None)
    args = ap.parse_args()

    releases_dir = args.out_root or (REPO / "build" / "releases")
    if args.verify:
        target = (releases_dir / "latest").resolve()
    else:
        target = assemble_release(releases_dir)

    report = verify_release(target)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
