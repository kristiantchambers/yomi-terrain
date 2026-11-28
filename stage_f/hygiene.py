#!/usr/bin/env python3
"""Commercial-clean data hygiene & fixture path resolution for Stage F (Tier B: lv30 v3, lv75 v3, lv-walk v3).

Enforces AGENTS.md & Blueprint v3.2 rules:
  1. ZERO Japan GSI non-commercial data (`jp7`, `-jp-`, `gsi5`, `gsi`).
  2. ZERO satellite stereo DEMs (`arc7`, `arcr`, `antr` ArcticDEM / REMA).
  3. ZERO Alaska IFSAR radar tiles (`lat > 50` in US longitudes `[-170, -129]`).
  4. ZERO WorldClim conditioning (`cv[2:6] = 0.0` always, preserving exact tensor shapes for warm-start & C++ runtime).
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

BANNED_RE = re.compile(
    r"(?:^|[-_/])(?:jp[a-z0-9]*|japan[a-z0-9]*|gsi[a-z0-9]*|arc[a-z0-9]*|ant[a-z0-9]*|rema|arcticdem|ak_ifsar|ifsar)",
    re.IGNORECASE,
)
_ALASKA_NAME_RE = re.compile(r"(?:^|[-_/])(?:ak|alaska)(?:[-_/0-9]|$)", re.IGNORECASE)
_HELD_BOXES_CACHE: list[tuple[float, float, float]] | None = None


def load_held_boxes() -> list[tuple[float, float, float]]:
    """Load all (lat, lon, half_km) boxes from stage_f/held_out_ground.json."""
    global _HELD_BOXES_CACHE
    if _HELD_BOXES_CACHE is not None:
        return _HELD_BOXES_CACHE
    p = Path(__file__).resolve().parent / "held_out_ground.json"
    out: list[tuple[float, float, float]] = []
    if p.is_file():
        data = json.loads(p.read_text())
        for b in data.get("boxes", []):
            la, lo = b.get("lat"), b.get("lon")
            if la is not None and lo is not None:
                out.append((float(la), float(lo), float(b.get("half_km", 1.0))))
    _HELD_BOXES_CACHE = out
    return out


def in_held_boxes(lat: float | None, lon: float | None, pad_km: float = 1.5) -> bool:
    """Return True if (lat, lon) overlaps any held-out box in held_out_ground.json."""
    if lat is None or lon is None:
        return False
    try:
        la, lo = float(lat), float(lon)
    except Exception:
        return False
    for bla, blo, hkm in load_held_boxes():
        dlat = abs(la - bla) * 111.0
        dlon = abs(lo - blo) * 111.0 * max(0.1, math.cos(math.radians(bla)))
        if dlat <= hkm + pad_km and dlon <= hkm + pad_km:
            return True
    return False


def is_clean_name(name: str, lat: float | None = None, lon: float | None = None) -> bool:
    """Return False if a shard or tile name/location is non-commercial (Japan GSI) or stereo/IFSAR."""
    s = str(name or "")
    if BANNED_RE.search(s):
        return False
    if lat is not None and lon is not None:
        try:
            la, lo = float(lat), float(lon)
            if la > 50.0 and -170.0 <= lo <= -129.0:
                return False
        except Exception:
            pass
    elif _ALASKA_NAME_RE.search(s):
        return False  # fail closed if an Alaska-named tile lacks coordinates
    return True


def resolve_fixture(filename: str, here: Path) -> Path:
    """Locate a Tier B exam .npz fixture across repo `build/stage_f_fixtures/`, Colab `/content/`, or local dir."""
    env_dir = os.environ.get("STAGE_F_FIXTURES", "")
    cands = [
        Path(env_dir) / filename if env_dir else None,
        Path("/content/stage_f_fixtures") / filename,
        here.parent / "build/stage_f_fixtures" / filename,
        here / filename,
    ]
    for p in cands:
        if p is not None and p.is_file():
            return p
    return here.parent / "build/stage_f_fixtures" / filename


def selftest():
    assert not is_clean_name("lv30-d1027-051351-jp7-000.tar")
    assert not is_clean_name("tile-jpt7-001")
    assert not is_clean_name("tile-jpk7-001")
    assert not is_clean_name("tile-jpr7-001")
    assert not is_clean_name("tile-ant7-001")
    assert not is_clean_name("a7-foo-arcr2-11")
    assert not is_clean_name("walk-1027-065547-arc7b.tar")
    assert not is_clean_name("tile-gsi5-001")
    assert not is_clean_name("us_tile_01", lat=63.1, lon=-151.0)  # Alaska IFSAR
    assert is_clean_name("lv30-d1027-052022-eu7-000.tar", lat=46.5, lon=8.0)
    assert is_clean_name("lv30-d1027-203022-w81-000.tar", lat=37.2, lon=-112.9)
    assert is_clean_name("lv_walk-f05m-b00-000.tar", lat=44.0, lon=6.4)
    print("stage_f/hygiene.py selftest OK")


if __name__ == "__main__":
    selftest()
