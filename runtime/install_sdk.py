#!/usr/bin/env python3
"""Zero-dependency 1-command SDK installer for Yomi-Terrain release bundles (`bin/yomi-terrain-install`).

Stages headers, native libraries (`@rpath`), CMake configs, and neural models (CoreML `.mlmodelc` + `.onnx` + `.safetensors`)
into Pilgrim, Godot, Unreal Engine, or any standard CMake prefix using APFS copy-on-write (`cp -c`) on macOS (~0 MB extra disk!).

Examples:
    ./bin/yomi-terrain-install --pilgrim ~/Code/Pilgrim
    ./bin/yomi-terrain-install --pilgrim ~/Code/Pilgrim --dry-run
    ./bin/yomi-terrain-install --godot   ~/Code/MyGodotGame
    ./bin/yomi-terrain-install --unreal  ~/Code/MyUE5Project/Plugins/YomiTerrain
    ./bin/yomi-terrain-install --prefix  /usr/local
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def find_sdk_root() -> Path:
    here = Path(__file__).resolve().parent
    # Installed inside `<sdk>/bin/yomi-terrain-install`
    if (here.parent / "manifest.json").is_file() and (here.parent / "include" / "yomi_terrain_sdk.h").is_file():
        return here.parent
    # Invoked from repo `runtime/install_sdk.py` -> resolve `build/releases/latest`
    repo = here.parent
    latest = repo / "build" / "releases" / "latest"
    if latest.exists() and (latest.resolve() / "manifest.json").is_file():
        return latest.resolve()
    raise FileNotFoundError("Could not locate staged Yomi-Terrain SDK root (run runtime/package_release.py first).")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle(sdk_root: Path) -> dict:
    manifest = json.loads((sdk_root / "manifest.json").read_text(encoding="utf-8"))
    sums = (sdk_root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in sums:
        line = line.strip()
        if not line:
            continue
        exp, rel = line.split("  ", 1)
        act = sha256_file(sdk_root / rel)
        if act != exp:
            raise RuntimeError(f"SDK integrity failure on {rel}: {act} != {exp}")
    return manifest


def clone_file(src: Path, dst: Path, dry_run: bool, actions: list[str]) -> None:
    actions.append(f"STAGE {src.name} -> {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if sys.platform == "darwin":
        r = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if r.returncode == 0:
            return
    shutil.copy2(src, dst)


def clone_tree(src_dir: Path, dst_dir: Path, dry_run: bool, actions: list[str]) -> None:
    for root, _, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            clone_file(Path(root) / fname, dst_dir / rel / fname, dry_run, actions)


def write_text_file(dst: Path, content: str, dry_run: bool, actions: list[str], mode: int | None = None) -> None:
    actions.append(f"WRITE {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    if mode is not None:
        os.chmod(dst, mode)


def install_pilgrim(sdk_root: Path, pilgrim_dir: Path, manifest: dict, dry_run: bool) -> dict:
    pilgrim_dir = pilgrim_dir.expanduser().resolve()
    if not pilgrim_dir.is_dir():
        raise FileNotFoundError(f"Pilgrim directory does not exist: {pilgrim_dir}")

    ver = manifest["version"]
    actions: list[str] = []

    inc_dst = pilgrim_dir / "build" / "tdrt" / "include"
    lib_dst = pilgrim_dir / "build" / "tdrt" / "bin" / "lib"
    mod_ver_dst = pilgrim_dir / "build" / "tdrt" / "models" / f"yomi-terrain-v{ver}"
    mod_cur_link = pilgrim_dir / "build" / "tdrt" / "models" / "current"

    clone_tree(sdk_root / "include", inc_dst, dry_run, actions)
    clone_tree(sdk_root / "lib", lib_dst, dry_run, actions)
    clone_tree(sdk_root / "cmake", pilgrim_dir / "build" / "tdrt" / "cmake", dry_run, actions)
    clone_tree(sdk_root / "models", mod_ver_dst, dry_run, actions)

    actions.append(f"SYMLINK {mod_cur_link} -> yomi-terrain-v{ver}")
    if not dry_run:
        mod_cur_link.parent.mkdir(parents=True, exist_ok=True)
        if mod_cur_link.exists() or mod_cur_link.is_symlink():
            mod_cur_link.unlink()
        mod_cur_link.symlink_to(f"yomi-terrain-v{ver}")

    env_map = {
        "YOMI_TERRAIN_SDK": str(pilgrim_dir / "build" / "tdrt"),
        "YOMI_TERRAIN_RUNTIME": str(lib_dst / "libyomi_runtime.dylib"),
        "YOMI_CAVES_RUNTIME": str(lib_dst / "libyomi_caves.dylib"),
        "YOMI_PHYSICS_RUNTIME": str(lib_dst / "libyomi_physics.dylib"),
        "TDRT_STAGE_G_240": str(mod_cur_link / "stage-g-240m"),
        "YOMI_TD_LAND_FIX": str(mod_cur_link / "lv30"),
        "YOMI_TD_WALL_FIX": str(mod_cur_link / "lv75"),
        "YOMI_TD_WALK_FIX": str(mod_cur_link / "lv-walk"),
        "YOMI_TERRAIN_PACKAGE_SHA256": manifest["package_sha256"],
    }
    active_json = {
        "name": "yomi-terrain",
        "version": ver,
        "abi_version": manifest["abi_version"],
        "package_sha256": manifest["package_sha256"],
        "source_sdk": str(sdk_root),
        "include_dir": str(inc_dst),
        "lib_dir": str(lib_dst),
        "models_dir": str(mod_cur_link),
        "environment": env_map,
    }
    write_text_file(
        pilgrim_dir / "build" / "tdrt" / "yomi-terrain-active.json",
        json.dumps(active_json, indent=2) + "\n",
        dry_run, actions,
    )
    sh_lines = ["#!/usr/bin/env sh", f"# Auto-generated by yomi-terrain v{ver} installer"]
    for k, v in env_map.items():
        sh_lines.append(f"export {k}={shlex.quote(v)}")
    write_text_file(
        pilgrim_dir / "build" / "tdrt" / "yomi-terrain-env.sh",
        "\n".join(sh_lines) + "\n",
        dry_run, actions, mode=0o755,
    )
    return {
        "ok": True,
        "target": "pilgrim",
        "dry_run": dry_run,
        "version": ver,
        "abi_version": manifest["abi_version"],
        "pilgrim_dir": str(pilgrim_dir),
        "staged_files": len(actions),
        "include_flag": f"-I{inc_dst}",
        "env_script": str(pilgrim_dir / "build" / "tdrt" / "yomi-terrain-env.sh"),
        "active_manifest": str(pilgrim_dir / "build" / "tdrt" / "yomi-terrain-active.json"),
    }


def install_engine_layout(sdk_root: Path, dest_dir: Path, target_kind: str, manifest: dict, dry_run: bool) -> dict:
    dest_dir = dest_dir.expanduser().resolve()
    actions: list[str] = []
    if target_kind == "godot":
        root = dest_dir / "addons" / "yomi_terrain"
        clone_tree(sdk_root / "include", root / "include", dry_run, actions)
        clone_tree(sdk_root / "lib", root / "bin", dry_run, actions)
        clone_tree(sdk_root / "cmake", root / "cmake", dry_run, actions)
        clone_tree(sdk_root / "models", root / "models", dry_run, actions)
        clone_file(sdk_root / "manifest.json", root / "manifest.json", dry_run, actions)
    elif target_kind == "unreal":
        root = dest_dir / "ThirdParty" / "YomiTerrain"
        clone_tree(sdk_root / "include", root / "Include", dry_run, actions)
        clone_tree(sdk_root / "lib", root / "Lib", dry_run, actions)
        clone_tree(sdk_root / "models", root / "Models", dry_run, actions)
        clone_file(sdk_root / "manifest.json", root / "manifest.json", dry_run, actions)
    else:  # standard CMake / Unix prefix
        root = dest_dir
        clone_tree(sdk_root / "include", root / "include", dry_run, actions)
        clone_tree(sdk_root / "lib", root / "lib", dry_run, actions)
        clone_tree(sdk_root / "cmake", root / "lib" / "cmake" / "YomiTerrain", dry_run, actions)
        clone_tree(sdk_root / "models", root / "share" / "yomi-terrain" / "models", dry_run, actions)
        clone_file(sdk_root / "manifest.json", root / "share" / "yomi-terrain" / "manifest.json", dry_run, actions)
    return {
        "ok": True,
        "target": target_kind,
        "dry_run": dry_run,
        "version": manifest["version"],
        "abi_version": manifest["abi_version"],
        "install_root": str(root),
        "staged_files": len(actions),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Install Yomi-Terrain plug-and-play SDK + models into a host project.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pilgrim", type=Path, help="Stage zero-copy into a Pilgrim repository checkout")
    grp.add_argument("--godot", type=Path, help="Stage into <project>/addons/yomi_terrain")
    grp.add_argument("--unreal", type=Path, help="Stage into <plugin>/ThirdParty/YomiTerrain")
    grp.add_argument("--prefix", type=Path, help="Stage into standard CMake prefix (include/, lib/, lib/cmake/YomiTerrain/)")
    grp.add_argument("--info", action="store_true", help="Verify SDK checksums and print bundle metadata")
    ap.add_argument("--dry-run", action="store_true", help="Preview staged paths without writing to disk")
    ap.add_argument("--sdk-root", type=Path, default=None, help="Explicit SDK bundle directory")
    args = ap.parse_args()

    sdk_root = args.sdk_root.expanduser().resolve() if args.sdk_root else find_sdk_root()
    manifest = verify_bundle(sdk_root)

    if args.info:
        print(json.dumps({
            "ok": True,
            "sdk_root": str(sdk_root),
            "version": manifest["version"],
            "abi_version": manifest["abi_version"],
            "package_sha256": manifest["package_sha256"],
            "total_files": manifest["total_files"],
        }, indent=2))
        return 0

    if args.pilgrim:
        res = install_pilgrim(sdk_root, args.pilgrim, manifest, args.dry_run)
    elif args.godot:
        res = install_engine_layout(sdk_root, args.godot, "godot", manifest, args.dry_run)
    elif args.unreal:
        res = install_engine_layout(sdk_root, args.unreal, "unreal", manifest, args.dry_run)
    else:
        res = install_engine_layout(sdk_root, args.prefix, "prefix", manifest, args.dry_run)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
