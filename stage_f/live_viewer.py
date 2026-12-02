#!/usr/bin/env python3
"""Yomi-Terrain Live Real-Time Interactive 3D WebGL Multi-LOD Viewer (`stage_f/live_viewer.py`).

Serves a self-contained Three.js WebGL2 interactive 3D terrain studio on `http://127.0.0.1:8765`
backed directly by Yomi-Terrain's 100% Apple Neural Engine (`~19 ms/tile`) multi-LOD streaming
engine (`ChunkLODExporter` + `UnifiedWorld` + `bake_geological_pbr` + watertight Stage-6 C++17
volumetric caves & undercut cliff alcoves).

Features:
  - 4 live streamable worlds: Moab 3DEP Redstone Canyon, Nordic Fjord Coast, Solaris Karst Gorge, Valdris Divide
  - Exact crack-free nested multi-LOD quadtree streaming (`LOD0 0.469 m` / `LOD1 1.875 m` / `LOD2 7.5 m` / `LOD3 30 m`)
  - Live on-demand `0.469 m` LOD0 + Stage-6 watertight volumetric cave/alcove streaming at any world location
  - Orbit + WASD/QE/Shift free-fly camera, PBR / Bare-Earth NW-315 Clay / Multi-LOD Wireframe / Volumetric X-Ray modes
  - Dynamic golden-hour sun elevation & azimuth sliders, atmospheric perspective haze, live ANE telemetry HUD

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/live_viewer.py --selftest
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/live_viewer.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
import threading
import time
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage_f.chunk_lod import ChunkLODExporter, DEFAULT_LODS  # noqa: E402
from stage_f.unified_world import UnifiedWorld, VolumetricAttachment  # noqa: E402
from stage_f.vista_render import bake_geological_pbr  # noqa: E402

VENDOR_DIR = REPO / "build/viewer_vendor"
CACHE_DIR = REPO / "build/viewer_cache"

_VENDOR_FILES = {
    "three.module.min.js": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.min.js",
    "OrbitControls.js": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js",
    "GLTFLoader.js": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/loaders/GLTFLoader.js",
    "BufferGeometryUtils.js": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/utils/BufferGeometryUtils.js",
}

PRESETS: dict[str, dict] = {
    "moab_canyon": {
        "label": "Moab 3DEP Canyon",
        "subtitle": "Real Earth USGS 3DEP 240m -> Pilgrim lv30-v2-karst + Strata + 1.875m/0.47m ANE",
        "kind": "geotiff",
        "tif": str(REPO / "build/test_3dep/USGS_13_n39w110.tif"),
        "family": "canyon",
        "biome": "moab_canyon",
        "sea_level": None,
        "sky_top": "#2d5584",
        "sky_horizon": "#e7c9a9",
        "fog_color": "#dcc3a8",
        "fog_density": 0.00014,
        "sun_elev": 18.0,
        "sun_az": 235.0,
        "water_color": "#1a4242",
    },
    "nordic_fjord": {
        "label": "Nordic Fjord Coast",
        "subtitle": "960m Continent -> G2 240m ANE -> lv30/7.5m/1.875m/0.47m ANE + Sea Caves",
        "kind": "preset",
        "preset": "fjords_coast",
        "anchor_m": [46560.0, 108000.0],
        "biome": "nordic_fjord",
        "sea_level": 0.0,
        "sky_top": "#1c3961",
        "sky_horizon": "#bdd0e2",
        "fog_color": "#b7cadc",
        "fog_density": 0.00016,
        "sun_elev": 14.0,
        "sun_az": 215.0,
        "water_color": "#0b2439",
    },
    "solaris_karst": {
        "label": "Solaris Karst Gorge",
        "subtitle": "Full 5-Stage ANE Limestone Karst Towers + Subtropical Canopy + Cave Portals",
        "kind": "preset",
        "preset": "solaris_archipelago",
        "anchor_m": [70560.0, 79200.0],
        "biome": "karst_gorge",
        "sea_level": None,
        "sky_top": "#2b597c",
        "sky_horizon": "#cfe0df",
        "fog_color": "#c7dada",
        "fog_density": 0.00017,
        "sun_elev": 22.0,
        "sun_az": 250.0,
        "water_color": "#184644",
    },
    "valdris_divide": {
        "label": "Valdris Divide",
        "subtitle": "Multi-Biome Continental Divide -> River Gorge + Undercut Cliff Alcoves",
        "kind": "preset",
        "preset": "valdris_divide",
        "anchor_m": None,
        "biome": "moab_canyon",
        "sea_level": None,
        "sky_top": "#284f7b",
        "sky_horizon": "#dfd0be",
        "fog_color": "#d5c7b7",
        "fog_density": 0.00015,
        "sun_elev": 20.0,
        "sun_az": 240.0,
        "water_color": "#193f45",
    },
}


def ensure_vendor_assets() -> None:
    """Ensure local Three.js ES modules exist in `build/viewer_vendor/` so viewer runs 100% same-origin."""
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in _VENDOR_FILES.items():
        dst = VENDOR_DIR / name
        if not dst.exists() or dst.stat().st_size < 1024:
            print(f"  [viewer] caching {name} from jsDelivr...", flush=True)
            urllib.request.urlretrieve(url, dst)


class WorldSession:
    """Holds one loaded `UnifiedWorld`, its `ChunkLODExporter`, volumetric attachment, and chunk cache."""

    def __init__(self, preset_id: str, seed: int = 42):
        cfg = PRESETS[preset_id]
        self.preset_id = preset_id
        self.cfg = cfg
        self.seed = int(seed)
        self.lock = threading.Lock()
        self.out_dir = CACHE_DIR / f"{preset_id}_s{self.seed}"
        self.out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        if cfg["kind"] == "geotiff":
            self.uw = UnifiedWorld.from_geotiff(
                cfg["tif"], family=cfg.get("family", "canyon"), seed=self.seed, mode_30m="unified_ane", g2_mode="ane",
            )
        else:
            self.uw = UnifiedWorld.from_preset(
                cfg["preset"], size=128, seed=self.seed, mode_30m="unified_ane", g2_mode="ane",
            )
        self.exporter = ChunkLODExporter(self.uw, lods=DEFAULT_LODS)

        if cfg.get("anchor_m") is not None:
            self.anchor_x, self.anchor_z = float(cfg["anchor_m"][0]), float(cfg["anchor_m"][1])
        else:
            self.anchor_x, self.anchor_z = self.uw.find_hero_river_canyon()

        # Snap visual world origin to center LOD2 tile so WebGL coordinates stay small & float32-crisp!
        lod2 = DEFAULT_LODS[2]  # 960 m
        self.c2_ix = int(math.floor(self.anchor_x / lod2.span_m))
        self.c2_iz = int(math.floor(self.anchor_z / lod2.span_m))
        self.origin_x = (self.c2_ix + 0.5) * lod2.span_m
        self.origin_z = (self.c2_iz + 0.5) * lod2.span_m

        # Attach Stage-6 C++17 volumetric caves / sea caves / undercut alcoves around the hero center
        self.att: VolumetricAttachment = self.uw.attach_volumetric_features(
            self.origin_x, self.origin_z, span_m=1920.0, dx_m=7.5, max_alcoves=5, seed=505,
        )

        # Sample elevation statistics over center 960 m for ideal camera & water placement
        H_mid, _, _ = self.uw.query_centered(7.5, self.origin_x, self.origin_z, 128, 128)
        self.h_min = float(H_mid.min())
        self.h_max = float(H_mid.max())
        self.h_p50 = float(np.percentile(H_mid, 50))
        if cfg["sea_level"] is not None:
            self.water_y = float(cfg["sea_level"])
        elif cfg["biome"] == "moab_canyon":
            self.water_y = float(np.percentile(H_mid, 3.0)) + 1.6
        else:
            self.water_y = None

        # Choose scenic hero camera vantage looking across the deepest relief
        self.cam_pos, self.cam_target = self._pick_camera(H_mid, 7.5)
        self.hero_vol_local = [
            round(float(self.att.hero_anchor_world[0]) - self.origin_x, 2),
            round(float(self.att.hero_anchor_world[1]), 2),
            round(float(self.att.hero_anchor_world[2]) - self.origin_z, 2),
        ]
        self.init_s = round(time.perf_counter() - t0, 2)
        self._chunk_meta: dict[tuple[int, int, int], dict] = {}
        print(
            f"  [viewer] loaded {preset_id} in {self.init_s:.2f}s | origin=({self.origin_x:.0f},{self.origin_z:.0f}) "
            f"| elev=[{self.h_min:.0f},{self.h_max:.0f}]m | vol={self.att.hero_feature}",
            flush=True,
        )

    def _pick_camera(self, H: np.ndarray, dx_m: float) -> tuple[list[float], list[float]]:
        ny, nx = H.shape
        span = nx * dx_m
        best_sc = -1e18
        best = ([0.0, self.h_max + 180.0, 520.0], [0.0, self.h_p50, 0.0])

        def _h_loc(lx: float, lz: float) -> float:
            cj = int(np.clip((lx + 0.5 * span) / dx_m, 0, nx - 1))
            ri = int(np.clip((lz + 0.5 * span) / dx_m, 0, ny - 1))
            return float(H[ri, cj])

        r_cam = 440.0 if self.cfg["biome"] == "nordic_fjord" else 560.0
        for deg in range(0, 360, 24):
            a = math.radians(deg)
            px, pz = r_cam * math.cos(a), r_cam * math.sin(a)
            tx, tz = -160.0 * math.cos(a), -160.0 * math.sin(a)
            hc = _h_loc(px, pz)
            if self.cfg["biome"] == "nordic_fjord":
                if hc > 30.0:
                    continue
                py = max(hc + 45.0, 62.0)
            else:
                py = max(hc + 140.0, self.h_p50 + 160.0)
            ts = np.linspace(0.15, 1.25, 18)
            hs = np.array([_h_loc(px + t * (tx - px), pz + t * (tz - pz)) for t in ts])
            relief = float(hs[7:].max() - np.percentile(hs[:9], 30))
            block = max(0.0, float(hs[:4].max()) - (py - 20.0))
            sc = relief - 3.5 * block
            if self.cfg["biome"] == "nordic_fjord":
                sc += 240.0 * float((hs[:7] <= 0.5).mean())
            if sc > best_sc:
                best_sc = sc
                ty = 0.55 * float(np.percentile(hs[5:14], 55)) + 0.45 * float(hs[7:].max()) - 20.0
                best = ([round(px, 1), round(py, 1), round(pz, 1)], [round(tx, 1), round(ty, 1), round(tz, 1)])
        return best

    def initial_plan(self) -> list[dict]:
        """Exact non-overlapping nested quadtree chunk plan:
          - Center 960 m tile subdivided into 4x4 LOD1 (1.875 m ANE, 240 m each)
          - Surrounding 8 LOD2 tiles (7.5 m ANE, 960 m each -> 2.88 km x 2.88 km)
          - Surrounding 8 LOD3 horizon tiles (30 m ANE, 3.84 km each -> 11.5 km x 11.5 km)
        """
        plan: list[dict] = []
        # 1) 4x4 LOD1 chunks inside the center LOD2 tile (ordered center-outward for fast perceived load!)
        c1_x0 = self.c2_ix * 4
        c1_z0 = self.c2_iz * 4
        lod1_list = []
        for dz in range(4):
            for dx in range(4):
                ix, iz = c1_x0 + dx, c1_z0 + dz
                d2 = (dx - 1.5) ** 2 + (dz - 1.5) ** 2
                lod1_list.append((d2, {"lod": 1, "cx": ix, "cz": iz}))
        lod1_list.sort(key=lambda t: t[0])
        plan.extend(item for _, item in lod1_list)

        # 2) 8 surrounding LOD2 chunks (3x3 minus center)
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                plan.append({"lod": 2, "cx": self.c2_ix + dx, "cz": self.c2_iz + dz})

        # 3) 8 surrounding LOD3 horizon chunks (3x3 around the parent LOD3 tile, minus center)
        lod3 = DEFAULT_LODS[3]  # 3840 m
        c3_ix = int(math.floor(self.origin_x / lod3.span_m))
        c3_iz = int(math.floor(self.origin_z / lod3.span_m))
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                plan.append({"lod": 3, "cx": c3_ix + dx, "cz": c3_iz + dz})
        return plan

    def get_or_build_chunk(self, lod: int, cx: int, cz: int, include_vol: bool = True) -> dict:
        """Stream one crack-free multi-LOD `.glb` chunk + geological PBR Albedo/Roughness/Normal + volumetric `.glb`."""
        key = (int(lod), int(cx), int(cz))
        with self.lock:
            if key in self._chunk_meta:
                return self._chunk_meta[key]

            spec = self.exporter._lod_by_id[int(lod)]
            t0 = time.perf_counter()
            meta = self.exporter.export_chunk(
                lod=int(lod),
                cx_idx=int(cx),
                cy_idx=int(cz),
                out_dir=self.out_dir,
                attachment=(self.att if (include_vol and int(lod) <= 1) else None),
                vol_step_m=0.80,
                bake_maps=True,
            )

            # Also bake crisp physics-driven geological Albedo & Roughness aligned 1:1 to this chunk!
            x0_m = float(cx) * spec.span_m
            z0_m = float(cz) * spec.span_m
            n_v = spec.cells + 1
            H = self.uw.query_height(spec.dx_m, x0_m, z0_m, n_v, n_v)
            chunk_dir = self.out_dir / f"lod{spec.lod}"
            stem = f"chunk_lod{spec.lod}_{cx}_{cz}"
            p_alb, p_rgh = bake_geological_pbr(
                H, spec.dx_m, x0_m, z0_m,
                biome=self.cfg["biome"], out_dir=chunk_dir, stem=stem, seed=self.seed,
            )

            rel_base = f"/assets/{self.out_dir.name}/lod{spec.lod}"
            local_off = [
                round(x0_m - self.origin_x, 3),
                0.0,
                round(z0_m - self.origin_z, 3),
            ]
            # Subtle vertical seating on outer LOD3 ring so it never z-fights adjacent LOD2 edges
            if int(lod) == 3:
                local_off[1] = -4.5

            out = {
                "key": f"{lod}_{cx}_{cz}",
                "lod": int(lod),
                "cx": int(cx),
                "cz": int(cz),
                "dx_m": float(spec.dx_m),
                "span_m": float(spec.span_m),
                "local_offset": local_off,
                "world_offset_m": meta["world_offset_m"],
                "bounds_world_m": meta["bounds_world_m"],
                "family": meta["family"],
                "vertices": meta["vertices"],
                "faces": meta["faces"],
                "glb_url": f"{rel_base}/{stem}.glb",
                "albedo_url": f"{rel_base}/{p_alb.name}",
                "roughness_url": f"{rel_base}/{p_rgh.name}",
                "normal_url": f"{rel_base}/{meta['maps']['normal']}",
                "volumetric": None,
                "query_ms": meta["query_ms"],
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "ane_timing": self.uw.timing_summary(),
            }
            if meta.get("volumetric") is not None:
                v = meta["volumetric"]
                out["volumetric"] = {
                    "glb_url": f"/assets/{self.out_dir.name}/{v['glb']}",
                    "watertight": v["watertight"],
                    "vertices": v["vertices"],
                    "faces": v["faces"],
                    "alcoves": v["alcoves"],
                    "has_caves": v["has_caves"],
                }
            self._chunk_meta[key] = out
            return out

    def metadata(self) -> dict:
        return {
            "preset_id": self.preset_id,
            "label": self.cfg["label"],
            "subtitle": self.cfg["subtitle"],
            "biome": self.cfg["biome"],
            "origin_world_m": [round(self.origin_x, 2), round(self.origin_z, 2)],
            "elev_range_m": [round(self.h_min, 1), round(self.h_max, 1)],
            "water_y": (round(self.water_y, 2) if self.water_y is not None else None),
            "cam_pos": self.cam_pos,
            "cam_target": self.cam_target,
            "hero_vol_local": self.hero_vol_local,
            "volumetric_summary": self.att.summary(),
            "style": {
                "sky_top": self.cfg["sky_top"],
                "sky_horizon": self.cfg["sky_horizon"],
                "fog_color": self.cfg["fog_color"],
                "fog_density": self.cfg["fog_density"],
                "sun_elev": self.cfg["sun_elev"],
                "sun_az": self.cfg["sun_az"],
                "water_color": self.cfg["water_color"],
            },
            "initial_chunks": self.initial_plan(),
            "lods": [{"lod": s.lod, "dx_m": s.dx_m, "span_m": s.span_m} for s in DEFAULT_LODS],
            "init_s": self.init_s,
            "presets": [
                {"id": k, "label": v["label"], "subtitle": v["subtitle"]}
                for k, v in PRESETS.items()
            ],
        }


class ViewerState:
    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self._lock = threading.Lock()
        self._sessions: dict[str, WorldSession] = {}

    def get_session(self, preset_id: str) -> WorldSession:
        if preset_id not in PRESETS:
            preset_id = "moab_canyon"
        with self._lock:
            if preset_id not in self._sessions:
                self._sessions[preset_id] = WorldSession(preset_id, seed=self.seed)
            return self._sessions[preset_id]


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="color-scheme" content="dark" />
<title>Yomi-Terrain Live 3D ANE Multi-LOD Studio</title>
<style>
  :root {
    --bg: #0c0f14;
    --panel: rgba(14, 18, 26, 0.80);
    --border: rgba(255, 255, 255, 0.11);
    --text: #eef2f7;
    --muted: #9aa7b8;
    --accent: #f0a45b;
    --accent-2: #5cc8ff;
    --ok: #5be09d;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, system-ui, sans-serif;
    font-size: 13px;
  }
  #viewport { position: fixed; inset: 0; width: 100%; height: 100%; display: block; }
  .hud {
    position: fixed; top: 14px; left: 14px; width: 312px; max-height: calc(100vh - 28px);
    overflow-y: auto; background: var(--panel); backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px 15px; box-shadow: 0 18px 48px rgba(0,0,0,0.48);
    z-index: 10; transition: transform 0.2s ease, opacity 0.2s ease;
  }
  .hud.collapsed { width: auto; padding: 10px 14px; }
  .hud.collapsed .hud-body { display: none; }
  .hud-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .brand { font-weight: 700; letter-spacing: 0.02em; font-size: 14px; display: flex; align-items: center; gap: 7px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 10px var(--ok); }
  .subtitle { color: var(--muted); font-size: 11px; line-height: 1.35; margin: 6px 0 12px; }
  .sec { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }
  .sec-label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 7px; font-weight: 600; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  button {
    appearance: none; border: 1px solid var(--border); background: rgba(255,255,255,0.05);
    color: var(--text); border-radius: 8px; padding: 7px 9px; font-size: 12px; font-weight: 500;
    cursor: pointer; transition: background 0.15s, border-color 0.15s, transform 0.08s;
    text-align: center;
  }
  button:hover { background: rgba(255,255,255,0.12); border-color: rgba(255,255,255,0.25); }
  button:active { transform: translateY(1px); }
  button.active { background: rgba(240, 164, 91, 0.22); border-color: var(--accent); color: #fff; }
  button.primary { background: rgba(92, 200, 255, 0.18); border-color: var(--accent-2); color: #e8f8ff; width: 100%; }
  button.primary:hover { background: rgba(92, 200, 255, 0.30); }
  button.icon-btn { padding: 4px 8px; font-size: 11px; color: var(--muted); }
  .slider-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 6px 0; }
  .slider-row label { color: var(--muted); font-size: 12px; min-width: 78px; }
  .slider-row input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .slider-row output { min-width: 36px; text-align: right; font-variant-numeric: tabular-nums; font-size: 11.5px; }
  .telemetry {
    position: fixed; bottom: 14px; left: 14px; right: 14px; pointer-events: none;
    display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; z-index: 9;
  }
  .pill {
    pointer-events: auto; background: var(--panel); backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 12px; font-size: 11.5px; color: var(--muted);
    display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
  }
  .pill b { color: var(--text); font-weight: 600; }
  .pill .ok { color: var(--ok); }
  .pill .acc { color: var(--accent); }
  .status-bar {
    position: fixed; top: 14px; right: 14px; z-index: 10;
    background: var(--panel); backdrop-filter: blur(14px); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 12px; font-size: 12px; display: flex; align-items: center; gap: 9px;
  }
  .spinner {
    width: 12px; height: 12px; border: 2px solid rgba(255,255,255,0.2);
    border-top-color: var(--accent-2); border-radius: 50%; animation: spin 0.7s linear infinite;
  }
  .spinner.hidden { display: none; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .kbd {
    display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10.5px;
    background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.16); color: var(--text);
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "/vendor/three.module.min.js"
  }
}
</script>
</head>
<body>
<canvas id="viewport"></canvas>

<aside class="hud" id="hud">
  <div class="hud-head">
    <div class="brand"><span class="dot"></span>Yomi-Terrain Live ANE</div>
    <button class="icon-btn" id="btnToggleHud" title="Collapse panel">Hide</button>
  </div>
  <div class="hud-body">
    <div class="subtitle" id="worldSubtitle">Loading real-time Apple Neural Engine multi-LOD terrain...</div>

    <div class="sec">
      <div class="sec-label">World Biome (100% ANE)</div>
      <div class="grid-2" id="presetButtons"></div>
    </div>

    <div class="sec">
      <div class="sec-label">Render Mode</div>
      <div class="grid-2" id="modeButtons">
        <button data-mode="pbr" class="active">Geological PBR</button>
        <button data-mode="clay">NW-315 Clay</button>
        <button data-mode="wire">Multi-LOD Wire</button>
        <button data-mode="xray">Volumetric X-Ray</button>
      </div>
    </div>

    <div class="sec">
      <div class="sec-label">Lighting &amp; Atmosphere</div>
      <div class="slider-row">
        <label for="sunElev">Sun Elev</label>
        <input id="sunElev" type="range" min="6" max="68" step="1" value="18" />
        <output id="sunElevVal">18°</output>
      </div>
      <div class="slider-row">
        <label for="sunAz">Sun Azim</label>
        <input id="sunAz" type="range" min="0" max="360" step="2" value="235" />
        <output id="sunAzVal">235°</output>
      </div>
      <div class="slider-row">
        <label for="fogScale">Haze</label>
        <input id="fogScale" type="range" min="0" max="200" step="5" value="100" />
        <output id="fogScaleVal">100%</output>
      </div>
    </div>

    <div class="sec">
      <div class="sec-label">Live ANE Streaming &amp; Stage-6 Caves</div>
      <div style="display:flex; flex-direction:column; gap:6px;">
        <button class="primary" id="btnStreamLod0">Stream 0.47m LOD0 + Caves Here (F)</button>
        <div class="grid-2">
          <button id="btnFlyVol">Fly to Cave/Alcove</button>
          <button id="btnResetCam">Reset Vista</button>
        </div>
      </div>
    </div>
  </div>
</aside>

<div class="status-bar" id="statusBar">
  <span class="spinner" id="spinner"></span>
  <span id="statusText">Initializing ANE Engine...</span>
</div>

<div class="telemetry">
  <div class="pill" id="statsPill">
    <span>FPS <b class="ok" id="statFps">--</b></span>
    <span>Tris <b id="statTris">0</b></span>
    <span>Chunks <b id="statChunks">0</b></span>
    <span>ANE Tile <b class="acc" id="statAne">-- ms</b></span>
    <span>Vol <b id="statVol">0</b></span>
  </div>
  <div class="pill">
    <span><span class="kbd">Drag</span> Orbit</span>
    <span><span class="kbd">WASD</span>/<span class="kbd">QE</span> Fly</span>
    <span><span class="kbd">Shift</span> Boost</span>
    <span id="statCoord">X 0m · Y 0m · Z 0m</span>
  </div>
</div>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from '/vendor/controls/OrbitControls.js';
import { GLTFLoader } from '/vendor/loaders/GLTFLoader.js';

const canvas = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.24;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 1.0, 42000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxDistance = 11000;
controls.minDistance = 8;

// Sky Dome (smooth atmospheric gradient + glowing solar disc)
const skyGeo = new THREE.SphereGeometry(24000, 32, 20);
const skyMat = new THREE.ShaderMaterial({
  side: THREE.BackSide,
  depthWrite: false,
  uniforms: {
    uTop: { value: new THREE.Color('#2d5584') },
    uHorizon: { value: new THREE.Color('#e7c9a9') },
    uSunDir: { value: new THREE.Vector3(0.5, 0.3, 0.5).normalize() },
  },
  vertexShader: `
    varying vec3 vDir;
    void main() {
      vDir = normalize(position);
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform vec3 uTop;
    uniform vec3 uHorizon;
    uniform vec3 uSunDir;
    varying vec3 vDir;
    void main() {
      vec3 d = normalize(vDir);
      float h = clamp(d.y, 0.0, 1.0);
      vec3 col = mix(uHorizon, uTop, pow(h, 0.52));
      float sunAmt = max(dot(d, normalize(uSunDir)), 0.0);
      col += vec3(1.0, 0.85, 0.62) * pow(sunAmt, 24.0) * 0.42;
      col += vec3(1.0, 0.96, 0.86) * smoothstep(0.9992, 0.99985, sunAmt) * 2.0;
      gl_FragColor = vec4(col, 1.0);
    }
  `,
});
const skyMesh = new THREE.Mesh(skyGeo, skyMat);
scene.add(skyMesh);

// Lights
const sunLight = new THREE.DirectionalLight(0xffe7c6, 3.8);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 50;
sunLight.shadow.camera.far = 4500;
sunLight.shadow.camera.left = -1100;
sunLight.shadow.camera.right = 1100;
sunLight.shadow.camera.top = 1100;
sunLight.shadow.camera.bottom = -1100;
sunLight.shadow.bias = -0.0005;
scene.add(sunLight);
scene.add(sunLight.target);

const hemiLight = new THREE.HemisphereLight(0xb8d4f4, 0x6b5848, 1.18);
scene.add(hemiLight);

// Groups
const terrainGroup = new THREE.Group();
const volGroup = new THREE.Group();
scene.add(terrainGroup);
scene.add(volGroup);

// Realistic Fresnel Sky-Reflecting & Animated Ripple Water Shader (never black without PMREM!)
let waterMesh = null;
let waterUniforms = null;
function setWaterPlane(y, colorHex, span = 24000) {
  if (waterMesh) {
    scene.remove(waterMesh);
    waterMesh.geometry.dispose();
    waterMesh.material.dispose();
    waterMesh = null;
    waterUniforms = null;
  }
  if (y === null || y === undefined) return;
  const geo = new THREE.PlaneGeometry(span, span, 1, 1);
  geo.rotateX(-Math.PI / 2);
  waterUniforms = {
    uTime: { value: 0.0 },
    uDeepColor: { value: new THREE.Color(colorHex || '#103048') },
    uSkyTop: { value: skyMat.uniforms.uTop.value.clone() },
    uSkyHorizon: { value: skyMat.uniforms.uHorizon.value.clone() },
    uSunDir: { value: skyMat.uniforms.uSunDir.value.clone() },
    uFogColor: { value: new THREE.Color(scene.fog ? scene.fog.color : '#b7cadc') },
    uFogDensity: { value: scene.fog ? scene.fog.density : 0.00014 },
  };
  const mat = new THREE.ShaderMaterial({
    uniforms: waterUniforms,
    transparent: true,
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uDeepColor;
      uniform vec3 uSkyTop;
      uniform vec3 uSkyHorizon;
      uniform vec3 uSunDir;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      varying vec3 vWorldPos;
      void main() {
        vec3 V = normalize(cameraPosition - vWorldPos);
        // Subtle multi-directional wind ripple normals
        vec2 p = vWorldPos.xz;
        float w1 = sin(p.x * 0.09 + p.y * 0.05 + uTime * 1.1) * cos(p.y * 0.11 - uTime * 0.8);
        float w2 = sin(p.x * 0.27 - p.y * 0.21 + uTime * 1.7);
        float w3 = cos(p.x * 0.62 + p.y * 0.48 - uTime * 2.1);
        vec3 N = normalize(vec3((w1 * 0.028 + w2 * 0.016 + w3 * 0.008), 1.0, (w1 * 0.024 - w2 * 0.018 + w3 * 0.009)));
        vec3 R = reflect(-V, N);
        float rY = clamp(R.y, 0.0, 1.0);
        vec3 skyRefl = mix(uSkyHorizon, uSkyTop, pow(rY, 0.55));
        float fresnel = 0.08 + 0.86 * pow(1.0 - max(dot(N, V), 0.0), 4.0);
        vec3 col = mix(uDeepColor, skyRefl, fresnel);
        // Crisp golden solar specular glint path on ripples
        vec3 H = normalize(normalize(uSunDir) + V);
        float spec = pow(max(dot(N, H), 0.0), 180.0) * 1.65 + pow(max(dot(N, H), 0.0), 28.0) * 0.22;
        col += vec3(1.0, 0.90, 0.72) * spec;
        // Exponential fog matching terrain atmosphere seamlessly
        float dist = length(cameraPosition - vWorldPos);
        float fogF = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
        col = mix(col, uFogColor, clamp(fogF, 0.0, 1.0));
        gl_FragColor = vec4(col, 0.96);
      }
    `,
  });
  waterMesh = new THREE.Mesh(geo, mat);
  waterMesh.position.y = y;
  scene.add(waterMesh);
}

// State
const gltfLoader = new GLTFLoader();
const texLoader = new THREE.TextureLoader();
const LOD_COLORS = [0x5be09d, 0x5cc8ff, 0xf0a45b, 0xd874ff];

let currentPreset = 'moab_canyon';
let worldMeta = null;
let renderMode = 'pbr';
let worldGenToken = 0;
let baseFogDensity = 0.00014;
const loadedChunks = new Map();
const loadedVols = new Set();
let totalTris = 0;
let lastAneMs = null;

// UI refs
const elSubtitle = document.getElementById('worldSubtitle');
const elPresetBtns = document.getElementById('presetButtons');
const elModeBtns = document.getElementById('modeButtons');
const elStatus = document.getElementById('statusText');
const elSpinner = document.getElementById('spinner');
const elSunElev = document.getElementById('sunElev');
const elSunAz = document.getElementById('sunAz');
const elFogScale = document.getElementById('fogScale');
const elSunElevVal = document.getElementById('sunElevVal');
const elSunAzVal = document.getElementById('sunAzVal');
const elFogScaleVal = document.getElementById('fogScaleVal');

function setStatus(text, busy = false) {
  elStatus.textContent = text;
  elSpinner.classList.toggle('hidden', !busy);
}

function updateSun() {
  const el = THREE.MathUtils.degToRad(Number(elSunElev.value));
  const az = THREE.MathUtils.degToRad(Number(elSunAz.value));
  elSunElevVal.textContent = `${elSunElev.value}°`;
  elSunAzVal.textContent = `${elSunAz.value}°`;
  const dir = new THREE.Vector3(
    Math.cos(el) * Math.sin(az),
    Math.sin(el),
    Math.cos(el) * Math.cos(az),
  ).normalize();
  skyMat.uniforms.uSunDir.value.copy(dir);
  if (waterUniforms) waterUniforms.uSunDir.value.copy(dir);
  sunLight.position.copy(controls.target).addScaledVector(dir, 1800);
  sunLight.target.position.copy(controls.target);
  const warmth = THREE.MathUtils.clamp((26 - Number(elSunElev.value)) / 20, 0, 1);
  sunLight.color.setRGB(1.0, 0.94 - 0.12 * warmth, 0.88 - 0.24 * warmth);
}

function updateFog() {
  const pct = Number(elFogScale.value);
  elFogScaleVal.textContent = `${pct}%`;
  if (scene.fog) {
    scene.fog.density = baseFogDensity * (pct / 100.0);
    if (waterUniforms) waterUniforms.uFogDensity.value = scene.fog.density;
  }
}

function makeTerrainMaterial(entry, mode) {
  if (mode === 'clay') {
    return new THREE.MeshStandardMaterial({
      color: 0xd6cfc4,
      roughness: 0.92,
      metalness: 0.0,
      normalMap: entry.normalTex,
      normalScale: new THREE.Vector2(0.85, 0.85),
    });
  }
  if (mode === 'wire') {
    return new THREE.MeshStandardMaterial({
      color: LOD_COLORS[entry.lod] || 0xffffff,
      roughness: 0.7,
      wireframe: true,
    });
  }
  if (mode === 'xray') {
    return new THREE.MeshStandardMaterial({
      map: entry.albedoTex,
      roughness: 0.85,
      transparent: true,
      opacity: 0.30,
      depthWrite: false,
    });
  }
  return new THREE.MeshStandardMaterial({
    map: entry.albedoTex,
    roughnessMap: entry.roughTex,
    roughness: 0.96,
    metalness: 0.02,
    normalMap: entry.normalTex,
    normalScale: new THREE.Vector2(0.70, 0.70),
  });
}

function applyRenderMode(mode) {
  renderMode = mode;
  for (const b of elModeBtns.querySelectorAll('button')) {
    b.classList.toggle('active', b.dataset.mode === mode);
  }
  for (const entry of loadedChunks.values()) {
    const m = makeTerrainMaterial(entry, mode);
    entry.mesh.material.dispose();
    entry.mesh.material = m;
  }
  for (const obj of volGroup.children) {
    obj.traverse((ch) => {
      if (ch.isMesh) {
        ch.material.emissiveIntensity = (mode === 'xray') ? 0.55 : 0.0;
        ch.material.wireframe = (mode === 'wire');
      }
    });
  }
}

function clearWorld() {
  for (const entry of loadedChunks.values()) {
    terrainGroup.remove(entry.mesh);
    entry.mesh.geometry.dispose();
    entry.mesh.material.dispose();
    if (entry.albedoTex) entry.albedoTex.dispose();
    if (entry.roughTex) entry.roughTex.dispose();
    if (entry.normalTex) entry.normalTex.dispose();
  }
  loadedChunks.clear();
  while (volGroup.children.length > 0) {
    const ch = volGroup.children.pop();
    ch.traverse((n) => {
      if (n.isMesh) { n.geometry.dispose(); n.material.dispose(); }
    });
  }
  loadedVols.clear();
  totalTris = 0;
  updateHudStats();
}

function updateHudStats() {
  document.getElementById('statTris').textContent = totalTris >= 1e6
    ? `${(totalTris / 1e6).toFixed(2)}M`
    : `${Math.round(totalTris / 1e3)}K`;
  document.getElementById('statChunks').textContent = String(loadedChunks.size);
  document.getElementById('statAne').textContent = lastAneMs !== null ? `${lastAneMs.toFixed(1)} ms` : '-- ms';
  document.getElementById('statVol').textContent = String(loadedVols.size);
}

function loadTextureAsync(url, isSrgb, flipY) {
  return new Promise((resolve) => {
    texLoader.load(url, (tex) => {
      tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.flipY = flipY;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      resolve(tex);
    }, undefined, () => resolve(null));
  });
}

function loadGlbAsync(url) {
  return new Promise((resolve, reject) => {
    gltfLoader.load(url, resolve, undefined, reject);
  });
}

async function streamChunk(preset, lod, cx, cz, token) {
  const key = `${lod}_${cx}_${cz}`;
  if (loadedChunks.has(key)) return;
  const resp = await fetch(`/api/chunk?preset=${encodeURIComponent(preset)}&lod=${lod}&cx=${cx}&cz=${cz}`);
  if (!resp.ok || token !== worldGenToken) return;
  const info = await resp.json();
  if (token !== worldGenToken || loadedChunks.has(key)) return;

  if (info.ane_timing) {
    const k = lod === 3 ? 'ane_30_ms' : (lod === 2 ? 'ane_75_ms' : (lod === 1 ? 'ane_walk2_ms' : 'ane_walk05_ms'));
    if (info.ane_timing[k]) lastAneMs = info.ane_timing[k].median_ms;
  }

  const [gltf, albedoTex, roughTex, normalTex] = await Promise.all([
    loadGlbAsync(info.glb_url),
    loadTextureAsync(info.albedo_url, true, true),
    loadTextureAsync(info.roughness_url, false, true),
    loadTextureAsync(info.normal_url, false, false),
  ]);
  if (token !== worldGenToken || loadedChunks.has(key)) return;

  let mesh = null;
  gltf.scene.traverse((o) => { if (o.isMesh && !mesh) mesh = o; });
  if (!mesh) return;

  const entry = { lod, cx, cz, info, mesh, albedoTex, roughTex, normalTex };
  mesh.material = makeTerrainMaterial(entry, renderMode);
  mesh.position.set(info.local_offset[0], info.local_offset[1], info.local_offset[2]);
  mesh.castShadow = lod <= 1;
  mesh.receiveShadow = true;
  terrainGroup.add(mesh);
  loadedChunks.set(key, entry);
  totalTris += info.faces || 0;

  if (info.volumetric && !loadedVols.has(info.volumetric.glb_url)) {
    loadedVols.add(info.volumetric.glb_url);
    loadGlbAsync(info.volumetric.glb_url).then((vg) => {
      if (token !== worldGenToken) return;
      vg.scene.position.set(info.local_offset[0], info.local_offset[1], info.local_offset[2]);
      vg.scene.traverse((ch) => {
        if (ch.isMesh) {
          ch.material = new THREE.MeshStandardMaterial({
            color: preset === 'moab_canyon' ? 0xb55e3d : (preset === 'nordic_fjord' ? 0x454a54 : 0x8d897f),
            emissive: 0x3b7fff,
            emissiveIntensity: renderMode === 'xray' ? 0.55 : 0.0,
            roughness: 0.86,
            metalness: 0.04,
            wireframe: renderMode === 'wire',
          });
          ch.castShadow = true;
          ch.receiveShadow = true;
        }
      });
      volGroup.add(vg.scene);
      totalTris += info.volumetric.faces || 0;
      updateHudStats();
    }).catch(() => {});
  }
  updateHudStats();
}

async function loadWorld(presetId) {
  const token = ++worldGenToken;
  currentPreset = presetId;
  clearWorld();
  setStatus(`Booting ${presetId} on Apple Neural Engine...`, true);

  const resp = await fetch(`/api/world?preset=${encodeURIComponent(presetId)}`);
  if (!resp.ok || token !== worldGenToken) return;
  worldMeta = await resp.json();
  if (token !== worldGenToken) return;

  // Render preset buttons once
  elPresetBtns.innerHTML = '';
  for (const p of worldMeta.presets) {
    const b = document.createElement('button');
    b.textContent = p.label;
    b.classList.toggle('active', p.id === presetId);
    b.onclick = () => loadWorld(p.id);
    elPresetBtns.appendChild(b);
  }
  elSubtitle.textContent = worldMeta.subtitle;

  // Apply biome sky, fog, sun & water
  const st = worldMeta.style;
  skyMat.uniforms.uTop.value.set(st.sky_top);
  skyMat.uniforms.uHorizon.value.set(st.sky_horizon);
  baseFogDensity = st.fog_density;
  scene.fog = new THREE.FogExp2(st.fog_color, baseFogDensity * (Number(elFogScale.value) / 100.0));
  elSunElev.value = st.sun_elev;
  // Auto cross-light the initial camera sightline (~65 deg to the side-front -> dramatic lit cliff faces, never back-lit dark!)
  const vx = worldMeta.cam_pos[0] - worldMeta.cam_target[0];
  const vz = worldMeta.cam_pos[2] - worldMeta.cam_target[2];
  const camAzDeg = (THREE.MathUtils.radToDeg(Math.atan2(vx, vz)) + 360) % 360;
  elSunAz.value = String(Math.round((camAzDeg + 58) % 360));
  setWaterPlane(worldMeta.water_y, st.water_color, worldMeta.biome === 'nordic_fjord' ? 28000 : 1200);

  camera.position.set(...worldMeta.cam_pos);
  controls.target.set(...worldMeta.cam_target);
  controls.update();
  updateSun();

  // Stream chunks progressively in batches of 4 so center 1.875m cliffs appear almost instantly!
  const plan = worldMeta.initial_chunks;
  let done = 0;
  for (let i = 0; i < plan.length; i += 4) {
    if (token !== worldGenToken) return;
    const batch = plan.slice(i, i + 4);
    setStatus(`ANE Streaming Multi-LOD (${done}/${plan.length})...`, true);
    await Promise.all(batch.map((c) => streamChunk(presetId, c.lod, c.cx, c.cz, token)));
    done += batch.length;
  }
  if (token === worldGenToken) {
    setStatus(`Live · ${worldMeta.label} (${loadedChunks.size} chunks · 11.5 km vista)`, false);
  }
}

async function streamLod0AtTarget() {
  if (!worldMeta) return;
  const token = worldGenToken;
  const wx = controls.target.x + worldMeta.origin_world_m[0];
  const wz = controls.target.z + worldMeta.origin_world_m[1];
  const span0 = 60.0;
  const c0x = Math.floor(wx / span0);
  const c0z = Math.floor(wz / span0);
  setStatus(`Streaming 0.47m LOD0 + Volumetrics at (${Math.round(wx)}, ${Math.round(wz)})...`, true);
  const jobs = [];
  for (const dz of [0, 1]) {
    for (const dx of [0, 1]) {
      jobs.push(streamChunk(currentPreset, 0, c0x + dx, c0z + dz, token));
    }
  }
  await Promise.all(jobs);
  if (token === worldGenToken) {
    setStatus(`Streamed 2×2 0.47m LOD0 foot-level chunks!`, false);
  }
}

// Controls & UI bindings
for (const b of elModeBtns.querySelectorAll('button')) {
  b.addEventListener('click', () => applyRenderMode(b.dataset.mode));
}
elSunElev.addEventListener('input', updateSun);
elSunAz.addEventListener('input', updateSun);
elFogScale.addEventListener('input', updateFog);
document.getElementById('btnStreamLod0').addEventListener('click', streamLod0AtTarget);
document.getElementById('btnResetCam').addEventListener('click', () => {
  if (!worldMeta) return;
  camera.position.set(...worldMeta.cam_pos);
  controls.target.set(...worldMeta.cam_target);
  controls.update();
});
document.getElementById('btnFlyVol').addEventListener('click', () => {
  if (!worldMeta) return;
  const [vx, vy, vz] = worldMeta.hero_vol_local;
  controls.target.set(vx, vy, vz);
  camera.position.set(vx + 75, vy + 45, vz + 85);
  controls.update();
  streamLod0AtTarget();
});
document.getElementById('btnToggleHud').addEventListener('click', (e) => {
  const hud = document.getElementById('hud');
  const col = hud.classList.toggle('collapsed');
  e.target.textContent = col ? 'Menu' : 'Hide';
});

// WASD / QE / Shift free-fly keyboard controls
const keys = new Set();
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  keys.add(k);
  if (k === 'f') streamLod0AtTarget();
});
window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Animation Loop
let lastT = performance.now();
let fpsAcc = 0, fpsFrames = 0, lastFpsT = lastT;
const fwd = new THREE.Vector3(), right = new THREE.Vector3(), move = new THREE.Vector3();

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - lastT) / 1000, 0.1);
  lastT = now;

  if (keys.size > 0) {
    camera.getWorldDirection(fwd);
    right.crossVectors(fwd, camera.up).normalize();
    move.set(0, 0, 0);
    if (keys.has('w') || keys.has('arrowup')) move.add(fwd);
    if (keys.has('s') || keys.has('arrowdown')) move.sub(fwd);
    if (keys.has('d') || keys.has('arrowright')) move.add(right);
    if (keys.has('a') || keys.has('arrowleft')) move.sub(right);
    if (keys.has('e')) move.y += 1;
    if (keys.has('q')) move.y -= 1;
    if (move.lengthSq() > 0) {
      const speed = (keys.has('shift') ? 520 : 180) * dt;
      move.normalize().multiplyScalar(speed);
      camera.position.add(move);
      controls.target.add(move);
    }
  }

  controls.update();
  skyMesh.position.copy(camera.position);
  if (waterUniforms) waterUniforms.uTime.value = now * 0.001;
  renderer.render(scene, camera);

  fpsFrames++;
  fpsAcc += dt;
  if (now - lastFpsT >= 450) {
    document.getElementById('statFps').textContent = String(Math.round(fpsFrames / Math.max(fpsAcc, 0.001)));
    fpsFrames = 0; fpsAcc = 0; lastFpsT = now;
    if (worldMeta) {
      const wx = Math.round(camera.position.x + worldMeta.origin_world_m[0]);
      const wy = Math.round(camera.position.y);
      const wz = Math.round(camera.position.z + worldMeta.origin_world_m[1]);
      document.getElementById('statCoord').textContent = `X ${wx}m · Y ${wy}m · Z ${wz}m`;
    }
  }
}

loadWorld('moab_canyon');
requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def _make_handler(state: ViewerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep console clean

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200, cache_ctrl: str = "no-cache"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_ctrl)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: dict, status: int = 200):
            self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status=status)

        def _serve_file(self, path: Path, cache_ctrl: str = "public, max-age=3600"):
            if not path.is_file():
                self._send_bytes(b"Not found", "text/plain", status=HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".glb":
                ctype = "model/gltf-binary"
            elif not ctype:
                ctype = "application/octet-stream"
            self._send_bytes(path.read_bytes(), ctype, status=200, cache_ctrl=cache_ctrl)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path.startswith("/vendor/"):
                name = Path(path).name
                if name in _VENDOR_FILES:
                    self._serve_file(VENDOR_DIR / name)
                    return
                self._send_bytes(b"Vendor file not found", "text/plain", status=404)
                return

            if path.startswith("/assets/"):
                rel = path[len("/assets/"):]
                target = (CACHE_DIR / rel).resolve()
                if not str(target).startswith(str(CACHE_DIR.resolve())):
                    self._send_bytes(b"Forbidden", "text/plain", status=403)
                    return
                self._serve_file(target)
                return

            if path == "/api/world":
                preset = qs.get("preset", ["moab_canyon"])[0]
                try:
                    sess = state.get_session(preset)
                    self._send_json(sess.metadata())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            if path == "/api/chunk":
                preset = qs.get("preset", ["moab_canyon"])[0]
                lod = int(qs.get("lod", ["1"])[0])
                cx = int(qs.get("cx", ["0"])[0])
                cz = int(qs.get("cz", ["0"])[0])
                try:
                    sess = state.get_session(preset)
                    self._send_json(sess.get_or_build_chunk(lod, cx, cz))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            self._send_bytes(b"Not found", "text/plain", status=404)

    return Handler


def start_server(host: str = "127.0.0.1", port: int = 8765, seed: int = 42, preload: str | None = "moab_canyon") -> ThreadingHTTPServer:
    ensure_vendor_assets()
    state = ViewerState(seed=seed)
    if preload:
        state.get_session(preload)
    srv = ThreadingHTTPServer((host, int(port)), _make_handler(state))
    return srv


def selftest() -> None:
    print("=== Yomi-Terrain Live 3D WebGL Multi-LOD Viewer Selftest ===", flush=True)
    srv = start_server(host="127.0.0.1", port=0, seed=42, preload="moab_canyon")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1) HTML + local vendor Three.js modules
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Yomi-Terrain Live ANE" in html
        for vp in ("/vendor/three.module.min.js", "/vendor/controls/OrbitControls.js", "/vendor/loaders/GLTFLoader.js", "/vendor/utils/BufferGeometryUtils.js"):
            b = urllib.request.urlopen(f"{base}{vp}").read()
            assert len(b) > 10_000, f"Vendor asset too small: {vp}"
        print("  OK index.html + 4 self-hosted Three.js r170 ES modules served locally", flush=True)

        # 2) World metadata API
        meta = json.loads(urllib.request.urlopen(f"{base}/api/world?preset=moab_canyon").read().decode("utf-8"))
        assert len(meta["initial_chunks"]) == 32, f"Expected 32 nested quadtree chunks, got {len(meta['initial_chunks'])}"
        print(f"  OK /api/world (moab_canyon): {len(meta['initial_chunks'])} quadtree chunks, vol={meta['volumetric_summary']['hero_feature']}", flush=True)

        # 3) Live on-demand ANE chunk streaming (.glb + Albedo + Roughness + Normal!)
        c0 = meta["initial_chunks"][0]
        ch = json.loads(urllib.request.urlopen(
            f"{base}/api/chunk?preset=moab_canyon&lod={c0['lod']}&cx={c0['cx']}&cz={c0['cz']}"
        ).read().decode("utf-8"))
        glb_b = urllib.request.urlopen(f"{base}{ch['glb_url']}").read()
        alb_b = urllib.request.urlopen(f"{base}{ch['albedo_url']}").read()
        nrm_b = urllib.request.urlopen(f"{base}{ch['normal_url']}").read()
        assert glb_b[:4] == b"glTF", "Invalid GLB header"
        assert alb_b[:4] == b"\x89PNG" and nrm_b[:4] == b"\x89PNG", "Invalid PNG header"
        print(
            f"  OK /api/chunk (LOD{ch['lod']}): {ch['faces']} tris, GLB={len(glb_b)//1024}KB, "
            f"Albedo={len(alb_b)//1024}KB, Normal={len(nrm_b)//1024}KB ({ch['total_ms']} ms)",
            flush=True,
        )
        print("PASS: Live 3D WebGL Multi-LOD Viewer selftest succeeded!", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preset", type=str, default="moab_canyon")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    srv = start_server(host=a.host, port=a.port, seed=a.seed, preload=a.preset)
    print(f"Yomi-Terrain Live 3D Multi-LOD Studio running at http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
