#!/usr/bin/env python3
"""Download public-domain USGS 3DEP 1-meter bare-earth GeoTIFF reference tiles (`03_recovered_scouts.md` §10).

Downloads strictly to `build/test_3dep_1m/` (gitignored scratch cache) via the official USGS TNMAccess API.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/download_3dep_1m.py --sites dead_horse_point great_sand_dunes
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/download_3dep_1m.py --all
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "build" / "test_3dep_1m"

# Exact verified sites from `03_recovered_scouts.md` §10 (lat, lon, bbox_half_deg)
SITES: dict[str, tuple[float, float, float]] = {
    "dead_horse_point": (38.470, -109.740, 0.005),
    "pr_karst":         (18.420,  -66.620, 0.005),
    "crater_lake":      (42.940, -122.100, 0.005),
    "shiprock":         (36.687, -108.836, 0.005),
    "yosemite":         (37.740, -119.580, 0.005),
    "lake_chelan":      (48.050, -120.350, 0.005),
    "great_sand_dunes": (37.750, -105.550, 0.005),
    "death_valley":     (36.250, -116.820, 0.005),
    "wax_lake":         (29.520,  -91.440, 0.005),
    "arches":           (38.7436, -109.4993, 0.005),
    "devils_postpile":  (37.625, -119.085, 0.005),
}


def query_tnm_1m(lat: float, lon: float, half_deg: float = 0.005) -> list[dict]:
    bbox = f"{lon - half_deg:.5f},{lat - half_deg:.5f},{lon + half_deg:.5f},{lat + half_deg:.5f}"
    qs = urllib.parse.urlencode({
        "datasets": "Digital Elevation Model (DEM) 1 meter",
        "bbox": bbox,
        "max": "10",
        "outputFormat": "JSON",
    })
    url = f"https://tnmaccess.nationalmap.gov/api/v1/products?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "yomi-terrain-3dep-ref/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = [it for it in data.get("items", []) if it.get("downloadURL", "").lower().endswith(".tif")]
    # Prefer newest publication date
    items.sort(key=lambda it: it.get("publicationDate", ""), reverse=True)
    return items


def download_site(name: str, max_tiles: int = 1) -> list[Path]:
    lat, lon, hdeg = SITES[name]
    site_dir = OUT_DIR / name
    site_dir.mkdir(parents=True, exist_ok=True)
    items = query_tnm_1m(lat, lon, hdeg)
    if not items:
        print(f"  [WARN] {name}: no 1m GeoTIFF returned by TNMAccess API", flush=True)
        return []
    saved = []
    for it in items[:max_tiles]:
        url = it["downloadURL"]
        fname = Path(urllib.parse.urlparse(url).path).name
        dst = site_dir / fname
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"  [CACHE] {name}: {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            saved.append(dst)
            continue
        print(f"  [DL] {name}: {it.get('title','')} ({it.get('publicationDate','')}) -> {dst.name} ...", flush=True)
        tmp = dst.with_suffix(".tif.part")
        req = urllib.request.Request(url, headers={"User-Agent": "yomi-terrain-3dep-ref/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        tmp.rename(dst)
        print(f"       done ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        saved.append(dst)
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", nargs="*", choices=list(SITES.keys()))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-tiles", type=int, default=1)
    args = ap.parse_args()
    targets = list(SITES.keys()) if args.all else (args.sites or ["dead_horse_point", "great_sand_dunes"])
    for s in targets:
        download_site(s, max_tiles=args.max_tiles)


if __name__ == "__main__":
    main()
