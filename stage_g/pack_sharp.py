#!/usr/bin/env python3
"""Phase 1 sharp bare-earth data & exam builder (`pack_sharp.py`).

Commercial-clean sources (see `docs/credits.md`):
  - Copernicus DEM GLO-30 + AUXFILES WBM on AWS Open Data (`copernicus-dem-30m`, COG overviews [2, 4, 8]).
  - Meta / WRI High Resolution Canopy Height Maps 10-deg average tiles on AWS (`dataforgood-fb-data`, CC BY 4.0).
  - USGS 3DEP 1/3 arcsec bare-earth LiDAR COGs on AWS (`prd-tnm`, Public Domain, float32 OVERVIEW_LEVEL=0 ~20 m,
    CONUS + HI + PR ONLY — strictly excluding all lat > 50 deg Alaska IFSAR radar tiles!).
  - NOAA ETOPO 2022 60s surface elevation (Public Domain).

Critical Carbon-High & Fable 5.2 verified invariants enforced here:
  1. WBM categorical codes (0=land, 1=ocean, 2=lake/lagoon, 3=river) are split into separate binary float32
     masks `(wbm == 1)` ocean and `(wbm == 2)` lake BEFORE `Resampling.average` LAEA warping (rivers excluded!).
  2. Meta CHM canopy subtraction (`meta-canopy-curve-v1`) is applied at 2"/1" BEFORE single-hop LAEA averaging
     and STRICTLY guarded by `(wbm == 0) & (dem > 0.25)` (zero lake-shore pits, zero coastal/depression artifacts).
  3. Exact LAEA rotated-footprint exclusion (`G.footprint_excluded_from_training`) against all 11 `HELD_BLOCKS`.
  4. Paired 3DEP LiDAR + co-registered 2" Copernicus windows stored at identical `(lat, lon)` with independent
     `h240` so `G2ShardDataset` computes `c960/u_plan/plan_hp/scale/drain` per source (cancelling NAVD88-EGM2008).
  5. Global 4" (900 px/deg) bare-earth mosaic uses 0.25 m uint16 (`scale=0.25, offset=-1000.0, nodata=0`)
     instead of 1.0 m int16, eliminating 1 m quantization Laplacian noise.

Usage:
  # Local Mac selftest (live 1-window AWS Cop+WBM+CHM+3DEP check, ~15 s):
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/pack_sharp.py --selftest

  # Colab High-RAM CPU VM:
  python3 -u stage_g/pack_sharp.py --build-exams --out-dir /content/v2_data --etopo /content/etopo_60s_surface.tif
  python3 -u stage_g/pack_sharp.py --pack-g2-global --out-dir /content/v2_data/g2_pack_v2 --n 30000 --etopo /content/etopo_60s_surface.tif
  python3 -u stage_g/pack_sharp.py --pack-g2-paired-lidar --out-dir /content/v2_data/g2_pack_v2 --n-pairs 1600 --etopo /content/etopo_60s_surface.tif
  python3 -u stage_g/pack_sharp.py --build-cop120 --out-dir /content/v2_data --etopo /content/etopo_60s_surface.tif
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import backfill_mosaic as BM  # noqa: E402
import exam240 as EX2  # noqa: E402
import exam960 as EX9  # noqa: E402
import g1_geometry as G1  # noqa: E402
import geometry as G  # noqa: E402
import pack_data as PD  # noqa: E402

COP_WBM_URL = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/AUXFILES/{w}.tif"
USGS_3DEP_S3_URL = "/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{tid}/USGS_13_{tid}.tif"
USGS_S3_LIST = "https://prd-tnm.s3.amazonaws.com/?list-type=2&prefix=StagedProducts/Elevation/13/TIFF/current/&delimiter=/"

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "AWS_NO_SIGN_REQUEST": "YES",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "FALSE",
}

# ---- Expanded 160-window held-out suite across all 11 HELD_BLOCKS (80 val + 80 test) ----
# Deterministic per-block stratified grids strictly inside each macro-block (with >= 0.45 deg inset from edges
# so 448x448 @ 240 m = 107.5 km padded footprint stays inside HELD_BLOCKS + 50 km training buffer!).
# Format: (block_name, target_n, default_family, gt60, has_lidar, is_coastal_block, explicit_seeds)
_EX2_BLOCK_SPECS = [
    ("colorado_plateau", 16, "canyon", False, True, False, [
        ("co_grand_canyon",  36.15, -112.15, "canyon",             False),
        ("co_zion",          37.25, -113.00, "canyon",             False),
        ("co_marble_canyon", 36.85, -111.75, "sandstone_hills",    False),
        ("co_san_francisco", 35.55, -112.00, "volcanic_highlands", False),
        ("co_monument_val",  36.98, -110.12, "table_mountains",    False),
        ("co_canyonlands",   38.25, -109.90, "canyon",             False),
        ("co_capitol_reef",  38.20, -111.20, "sandstone_hills",    False),
        ("co_escalante",     37.65, -111.45, "canyon",             False),
        ("co_bryce",         37.60, -112.20, "badlands",           False),
        ("co_san_rafael",    38.95, -110.75, "sandstone_hills",    False),
        ("co_book_cliffs",   39.25, -109.85, "table_mountains",    False),
        ("co_kaibab",        36.50, -112.25, "canyon",             False),
        ("co_navajo_mtn",    37.05, -110.85, "sandstone_hills",    False),
        ("co_henry_mtns",    38.05, -110.75, "volcanic_highlands", False),
        ("co_paria",         37.15, -111.95, "badlands",           False),
        ("co_painted_des",   35.65, -110.65, "badlands",           False),
    ]),
    ("alps_dolomites", 16, "glacial", False, False, False, [
        ("alps_bernese",     46.55,   7.85, "glacial", False),
        ("alps_dolomites",   46.60,  11.73, "glacial", False),
        ("alps_mont_blanc",  45.85,   6.85, "glacial", False),
        ("alps_geneva_lake", 46.42,   6.60, "glacial", False),
        ("alps_maggiore",    46.05,   8.65, "glacial", False),
        ("alps_como",        46.05,   9.30, "glacial", False),
        ("alps_garda",       45.70,  10.75, "glacial", False),
        ("alps_constance",   47.55,   9.45, "glacial", False),
        ("alps_matterhorn",  46.00,   7.70, "glacial", False),
        ("alps_engadin",     46.48,   9.85, "glacial", False),
        ("alps_ortler",      46.50,  10.55, "glacial", False),
        ("alps_zillertal",   47.05,  11.80, "glacial", False),
        ("alps_glarus",      46.92,   9.05, "glacial", False),
        ("alps_dauphine",    45.05,   6.35, "glacial", False),
        ("alps_aosta",       45.65,   7.40, "glacial", False),
        ("alps_bregenz",     47.35,  10.05, "glacial", False),
    ]),
    ("himalaya_tibet", 16, "glacial", False, False, False, [
        ("him_everest",      27.95,  86.85, "glacial",         False),
        ("him_annapurna",    28.55,  84.55, "glacial",         False),
        ("him_tibet",        29.80,  88.20, "basin_and_range", False),
        ("him_kanchenjunga", 27.70,  88.15, "glacial",         False),
        ("him_dhaulagiri",   28.70,  83.95, "glacial",         False),
        ("him_manaslu",      28.55,  84.95, "glacial",         False),
        ("him_langtang",     28.25,  85.55, "glacial",         False),
        ("him_mustang",      29.15,  84.05, "canyon",          False),
        ("him_tsangpo_w",    29.35,  85.30, "basin_and_range", False),
        ("him_tsangpo_e",    29.40,  87.40, "basin_and_range", False),
        ("him_shigatse",     29.25,  88.90, "basin_and_range", False),
        ("him_namtso_w",     30.75,  88.80, "basin_and_range", False),
        ("him_changtang_w",  30.80,  84.50, "basin_and_range", False),
        ("him_changtang_c",  30.65,  86.50, "basin_and_range", False),
        ("him_arun_gorge",   27.75,  87.35, "canyon",          False),
        ("him_pokhara",      28.10,  84.10, "glacial",         False),
    ]),
    ("guilin_karst", 14, "karst", False, False, False, [
        ("karst_guilin",     24.92, 110.48, "karst",         False),
        ("karst_guangxi",    23.90, 108.20, "karst",         False),
        ("karst_guizhou",    25.70, 109.20, "karst_plateau", False),
        ("karst_yangshuo",   24.75, 110.50, "karst",         False),
        ("karst_hechi",      24.65, 108.05, "karst",         False),
        ("karst_liuzhou",    24.35, 109.40, "karst",         False),
        ("karst_duan",       23.95, 108.10, "karst",         False),
        ("karst_bama",       24.15, 107.45, "karst",         False),
        ("karst_libo",       25.40, 107.90, "karst_plateau", False),
        ("karst_rongshui",   25.25, 109.25, "karst_plateau", False),
        ("karst_hezhou",     24.45, 111.45, "karst",         False),
        ("karst_nanning_n",  23.25, 108.55, "karst",         False),
        ("karst_chongzuo",   22.95, 107.50, "karst",         False),
        ("karst_wuzhou_n",   23.60, 111.10, "shale_hills",   False),
    ]),
    ("sahara_tassili", 14, "sand_sea", False, False, False, [
        ("sahara_tassili",   24.50,   9.50, "sand_sea",        False),
        ("sahara_djado",     23.10,  11.20, "table_mountains", False),
        ("sahara_erg_admer", 24.15,   8.80, "sand_sea",        False),
        ("sahara_ubari",     25.95,  11.75, "sand_sea",        False),
        ("sahara_murzuq",    24.70,  11.80, "sand_sea",        False),
        ("sahara_akakus",    25.15,  10.35, "table_mountains", False),
        ("sahara_djanet",    24.55,   9.45, "sandstone_pillars", False),
        ("sahara_illizi",    26.05,   8.45, "table_mountains", False),
        ("sahara_hoggar_e",  23.50,   7.20, "granite_domes",   False),
        ("sahara_tadrart",   23.70,  10.45, "sandstone_pillars", False),
        ("sahara_in_azz",    22.25,   8.90, "sand_sea",        False),
        ("sahara_mangeni",   22.40,  11.80, "table_mountains", False),
        ("sahara_amguid",    26.00,   7.10, "canyon",          False),
        ("sahara_tafet",     22.90,   7.80, "sand_sea",        False),
    ]),
    ("andes_coast", 14, "canyon", False, False, True, [
        ("andes_iquique",    -20.50, -70.05, "canyon",             True),
        ("andes_licancabur", -22.20, -68.00, "volcanic_highlands", False),
        ("andes_cordillera", -19.50, -69.50, "canyon",             False),
        ("andes_arica",      -19.00, -70.10, "canyon",             True),
        ("andes_pisagua",    -19.60, -70.05, "canyon",             True),
        ("andes_tocopilla",  -22.10, -70.05, "canyon",             True),
        ("andes_calama",     -22.45, -68.90, "basin_and_range",    False),
        ("andes_atacama_n",  -22.90, -68.25, "basin_and_range",    False),
        ("andes_isluga",     -19.20, -68.80, "volcanic_highlands", False),
        ("andes_sajama_s",   -19.10, -67.80, "volcanic_highlands", False),
        ("andes_uyuni_w",    -20.30, -67.60, "plains",             False),
        ("andes_ollague",    -21.30, -68.25, "volcanic_highlands", False),
        ("andes_pica",       -20.50, -69.30, "canyon",             False),
        ("andes_tarapaca",   -21.40, -69.50, "basin_and_range",    False),
    ]),
    ("norway_fjords_gt60", 14, "fjords", True, False, True, [
        ("norway_sognefjord",  61.15,  6.50, "fjords",  True),
        ("norway_geiranger",   62.10,  7.10, "fjords",  True),
        ("norway_namdalen",    64.20, 11.50, "fjords",  True),
        ("norway_hardanger",   60.85,  6.85, "fjords",  True),
        ("norway_jotunheim",   61.60,  8.35, "glacial", False),
        ("norway_nordfjord",   61.85,  6.15, "fjords",  True),
        ("norway_romsdal",     62.55,  7.85, "fjords",  True),
        ("norway_dovre",       62.30,  9.55, "glacial", False),
        ("norway_trondheim",   63.45, 10.45, "fjords",  True),
        ("norway_fosen",       63.85, 10.20, "fjords",  True),
        ("norway_snasa",       64.25, 12.40, "shield_lake_country", False),
        ("norway_helgeland",   65.05, 12.25, "fjords",  True),
        ("norway_sunndal",     62.65,  8.75, "glacial", False),
        ("norway_gudbrand",    61.45, 10.10, "glacial", False),
    ]),
    ("alaska_brooks_gt60", 12, "glacial", True, False, False, [
        ("alaska_denali",      63.10, -151.00, "glacial",     False),
        ("alaska_yukon",       65.80, -147.50, "shale_hills", False),
        ("alaska_tanana",      64.80, -145.50, "plains",      False),
        ("alaska_kantishna",   63.55, -151.10, "glacial",     False),
        ("alaska_healy",       63.85, -149.00, "glacial",     False),
        ("alaska_delta",       63.70, -145.75, "glacial",     False),
        ("alaska_fairbanks_n", 65.10, -147.60, "shale_hills", False),
        ("alaska_white_mtns",  65.65, -146.20, "shale_hills", False),
        ("alaska_yukon_fl",    66.35, -146.50, "plains",      False),
        ("alaska_ray_mtns",    65.65, -150.60, "shale_hills", False),
        ("alaska_minchumina",  63.90, -152.20, "plains",      False),
        ("alaska_circle",      65.60, -144.30, "shale_hills", False),
    ]),
    ("mississippi_floodplain", 14, "plains", False, True, False, [
        ("ms_vicksburg",       32.45, -90.95, "plains",      False),
        ("ms_greenville",      33.40, -91.05, "plains",      False),
        ("ms_yazoo",           32.85, -90.45, "plains",      False),
        ("ms_greenwood",       33.50, -90.20, "plains",      False),
        ("ms_clarksdale",      34.20, -90.55, "plains",      False),
        ("ms_helena",          34.55, -90.65, "plains",      False),
        ("ms_forrest_city",    35.00, -90.75, "plains",      False),
        ("ms_memphis_w",       35.10, -90.25, "plains",      False),
        ("ms_stuttgart",       34.45, -91.45, "plains",      False),
        ("ms_pine_bluff",      34.15, -91.60, "plains",      False),
        ("ms_monticello",      33.55, -91.50, "plains",      False),
        ("ms_monroe_e",        32.55, -91.50, "plains",      False),
        ("ms_tallahatchie",    33.90, -90.10, "plains",      False),
        ("ms_oxford_w",        34.45, -89.65, "shale_hills", False),
    ]),
    ("amazon_rainforest", 14, "plains", False, False, False, [
        ("amz_manaus_w",       -3.10, -60.65, "plains", False),
        ("amz_manacapuru",     -3.35, -61.20, "plains", False),
        ("amz_coari",          -4.05, -63.15, "plains", False),
        ("amz_tefe",           -3.40, -64.45, "plains", False),
        ("amz_solimoes_c",     -3.70, -62.20, "plains", False),
        ("amz_negro_mid",      -2.40, -61.10, "plains", False),
        ("amz_negro_up",       -1.60, -62.10, "plains", False),
        ("amz_jau",            -2.10, -62.70, "plains", False),
        ("amz_japura_e",       -1.80, -64.30, "plains", False),
        ("amz_purus_low",      -4.00, -61.45, "plains", False),
        ("amz_unini",          -1.70, -63.50, "plains", False),
        ("amz_anavilhanas",    -2.70, -60.75, "plains", False),
        ("amz_barcelos_s",     -1.50, -63.00, "plains", False),
        ("amz_beruri",         -3.95, -61.85, "plains", False),
    ]),
    ("great_plains_steppe", 16, "plains", False, True, False, [
        ("gp_badlands",        43.80, -102.35, "badlands",    False),
        ("gp_black_hills_e",   44.10, -103.00, "shale_hills", False),
        ("gp_cheyenne_riv",    44.50, -101.85, "badlands",    False),
        ("gp_pierre",          44.40, -100.35, "plains",      False),
        ("gp_oahe_n",          45.25, -100.30, "plains",      False),
        ("gp_chamberlain",     43.80,  -99.30, "plains",      False),
        ("gp_rosebud",         43.25, -100.80, "plains",      False),
        ("gp_pine_ridge",      43.10, -102.30, "badlands",    False),
        ("gp_winner",          43.35,  -99.80, "plains",      False),
        ("gp_huron_w",         44.40,  -99.10, "plains",      False),
        ("gp_mobridge",        45.50, -100.45, "plains",      False),
        ("gp_faith",           45.05, -102.05, "plains",      False),
        ("gp_bison",           45.50, -102.45, "plains",      False),
        ("gp_aberdeen_w",      45.45,  -99.10, "plains",      False),
        ("gp_niobrara_n",      42.95, -101.50, "sand_sea",    False),
        ("gp_valentine_n",     42.95, -100.50, "sand_sea",    False),
    ]),
]

# Explicit bare-sand aeolian dune sites in CONUS (strictly verified non-held) for paired LiDAR oversampling!
CONUS_DUNE_ANCHORS = [
    (37.73, -105.51, "sand_sea"),   # Great Sand Dunes NP, CO
    (32.78, -106.33, "sand_sea"),   # White Sands NP, NM
    (32.98, -115.13, "sand_sea"),   # Algodones / Imperial Dunes, CA
    (42.89, -115.69, "sand_sea"),   # Bruneau Dunes, ID
    (34.89, -115.72, "sand_sea"),   # Kelso Dunes, Mojave CA
    (35.69, -116.23, "sand_sea"),   # Dumont Dunes, CA
    (36.61, -117.11, "sand_sea"),   # Mesquite / Stovepipe Wells Dunes, Death Valley CA
    (39.67, -112.31, "sand_sea"),   # Little Sahara Dunes, UT
    (41.90, -108.90, "sand_sea"),   # Killpecker Sand Dunes, WY
    (43.95, -111.90, "sand_sea"),   # St. Anthony Sand Dunes, ID
    (41.55, -101.50, "sand_sea"),   # Nebraska Sandhills SW (strictly south of great_plains_steppe + 50 km!)
    (41.65, -100.60, "sand_sea"),   # Nebraska Sandhills SC
    (41.75,  -99.70, "sand_sea"),   # Nebraska Sandhills SE
    (41.40, -102.20, "sand_sea"),   # Nebraska Sandhills W
    (31.63, -102.82, "sand_sea"),   # Monahans Sandhills, TX
    (32.35, -103.80, "sand_sea"),   # Mescalero Sands, NM
    (43.75, -124.15, "sand_sea"),   # Oregon Dunes NRA, OR
]

# Non-held CONUS sharp bare-earth canyon / mesa / badlands / sandstone rim anchors (strictly filtered outside HELD_BLOCKS + 50 km!)
CONUS_CANYON_MESA_ANCHORS = [
    # Idaho / Oregon / Nevada volcanic & incised plateau canyons
    (45.55, -116.55, "canyon"),          # Hells Canyon / Snake River Gorge, ID/OR
    (42.82, -115.68, "canyon"),          # Bruneau & Jarbidge Canyons, ID
    (42.55, -117.15, "canyon"),          # Owyhee Canyonlands, OR/ID
    (43.10, -117.35, "canyon"),          # Succor Creek / Leslie Gulch, OR
    (42.60, -114.45, "canyon"),          # Twin Falls / Snake River Rim, ID
    (44.55, -120.25, "badlands"),        # John Day / Painted Hills, OR
    (45.65, -121.15, "canyon"),          # Columbia River Gorge / Deschutes, OR/WA
    (47.65, -119.30, "canyon"),          # Grand Coulee / Dry Falls Scablands, WA
    (46.70, -118.20, "canyon"),          # Palouse Falls / Channeled Scablands, WA
    # New Mexico / Texas mesas, canyons, badlands, escarpments
    (36.48, -105.73, "canyon"),          # Rio Grande Gorge / Taos Plateau, NM
    (36.25, -106.65, "table_mountains"), # Chama / Abiquiu / Ghost Ranch Mesas, NM
    (35.05, -107.90, "table_mountains"), # El Malpais / Acoma Mesa, NM
    (33.25, -108.25, "canyon"),          # Gila Cliff Canyons, NM
    (32.10, -104.70, "canyon"),          # Guadalupe Mountains / McKittrick Canyon, TX/NM
    (34.95, -101.66, "canyon"),          # Palo Duro Canyon, TX
    (34.42, -101.06, "canyon"),          # Caprock Canyons, TX
    (29.18, -103.60, "canyon"),          # Big Bend / Santa Elena Canyon, TX
    (29.22, -102.90, "canyon"),          # Big Bend / Boquillas Canyon, TX
    (29.95, -101.00, "canyon"),          # Devils River / Pecos High Bridge Canyon, TX
    # Wyoming / Montana / Colorado / South Dakota / North Dakota (strictly outside held blocks!)
    (45.08, -108.15, "canyon"),          # Bighorn Canyon, WY/MT
    (43.45, -108.18, "canyon"),          # Wind River Canyon, WY
    (41.15, -109.50, "canyon"),          # Flaming Gorge North, WY
    (44.58, -104.72, "table_mountains"), # Devils Tower / Bear Lodge, WY
    (43.82, -102.35, "badlands"),        # Badlands NP (south of great_plains_steppe check), SD
    (46.97, -103.45, "badlands"),        # Theodore Roosevelt Badlands, ND
    (47.60, -103.35, "badlands"),        # Little Missouri Badlands North, ND
    (38.58, -107.72, "canyon"),          # Black Canyon of the Gunnison, CO
    (38.46, -105.33, "canyon"),          # Royal Gorge / Arkansas Canyon, CO
    (37.65, -103.55, "canyon"),          # Purgatoire River Canyon / Comanche, CO
    (40.95, -103.90, "table_mountains"), # Pawnee Buttes, CO
    # Arizona / Nevada / California arid canyons, sandstone fins, deep gorges (outside Colorado Plateau!)
    (33.80, -110.50, "canyon"),          # Salt River Canyon, AZ
    (32.02, -109.35, "sandstone_pillars"), # Chiricahua Pinnacles, AZ
    (34.30, -111.35, "canyon"),          # Mogollon Rim / Tonto Creek, AZ
    (36.44, -114.53, "sandstone_hills"), # Valley of Fire, NV
    (36.13, -115.42, "sandstone_hills"), # Red Rock Canyon, NV
    (36.50, -117.00, "badlands"),        # Death Valley / Panamint Canyons, CA
    (36.80, -118.65, "canyon"),          # Kings Canyon, CA
    (37.55, -118.60, "canyon"),          # Owens River Gorge / Volcanic Tableland, CA
    (39.95, -121.30, "canyon"),          # Feather River Canyon, CA
    (37.60, -119.55, "granite_domes"),   # Yosemite / Merced Gorge, CA
    (35.30, -118.55, "canyon"),          # Kern River Canyon, CA
]


def _ensure_etopo(etopo_path: Path) -> Path:
    etopo_path = Path(etopo_path)
    if etopo_path.is_file() and etopo_path.stat().st_size > 100_000_000:
        return etopo_path
    etopo_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NOAA ETOPO 2022 60s -> {etopo_path} ...", flush=True)
    ok = BM._download_file(BM.ETOPO_URL, etopo_path, connections=8)
    assert ok and etopo_path.is_file(), f"Failed to download ETOPO 2022 to {etopo_path}"
    return etopo_path


def _cop_tile_name(lat_i: int, lon_i: int) -> str:
    ns = "N" if lat_i >= 0 else "S"
    ew = "E" if lon_i >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00_{ew}{abs(lon_i):03d}_00_DEM"


def _usgs_tid(lat_top: int, lon_left: int) -> str:
    ns = "n" if lat_top >= 0 else "s"
    ew = "e" if lon_left >= 0 else "w"
    return f"{ns}{abs(lat_top):02d}{ew}{abs(lon_left):03d}"


def _list_usgs_conus_hi_pr_tiles() -> set[tuple[int, int]]:
    """List available 1x1 deg USGS 3DEP 1/3\" tiles in CONUS + HI + PR (STRICTLY ZERO Alaska lat > 50!).

    Returns set of `(lat_sw, lon_sw)` integer SW corners (note USGS tile nXXwYYY covers [XX-1..XX, -YYY..-YYY+1]).
    """
    import urllib.parse
    import xml.etree.ElementTree as ET

    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    pat = re.compile(r"([ns])(\d\d)([ew])(\d\d\d)/?$")
    token = None
    out: set[tuple[int, int]] = set()
    while True:
        url = USGS_S3_LIST + ("&continuation-token=" + urllib.parse.quote(token, safe="") if token else "")
        xml = urllib.request.urlopen(url, timeout=45).read()
        root = ET.fromstring(xml)
        for cp in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns):
            m = pat.search(cp.text or "")
            if not m:
                continue
            lat_top = int(m.group(2)) * (1 if m.group(1) == "n" else -1)
            lon_left = int(m.group(4)) * (1 if m.group(3) == "e" else -1)
            lat_sw = lat_top - 1
            # STRICTLY exclude Alaska (lat_top > 50 -> IFSAR radar!) & remote non-CONUS/HI/PR atolls
            in_conus = (24 <= lat_sw <= 49) and (-125 <= lon_left <= -66)
            in_hi = (18 <= lat_sw <= 22) and (-161 <= lon_left <= -154)
            in_pr = (17 <= lat_sw <= 18) and (-68 <= lon_left <= -65)
            if in_conus or in_hi or in_pr:
                out.add((lat_sw, lon_left))
        trunc = root.find(".//s3:IsTruncated", ns)
        if trunc is None or trunc.text != "true":
            break
        token = root.find(".//s3:NextContinuationToken", ns).text
    return out


def _read_chm_deg_from_file(chm_path: Path, lat_i: int, lon_i: int, out_h: int, out_w: int) -> np.ndarray | None:
    """Read 1x1 deg slice of a local 10x10 deg Meta CHM GeoTIFF averaged cleanly to (out_h, out_w) metres."""
    try:
        with rasterio.open(chm_path) as src:
            # Verify overlap
            b = src.bounds
            if lon_i >= b.right - 1e-3 or (lon_i + 1) <= b.left + 1e-3 or lat_i >= b.top - 1e-3 or (lat_i + 1) <= b.bottom + 1e-3:
                return None
            # Pixel window inside 10-deg tile (EPSG:4326)
            col0, row0 = ~src.transform * (float(lon_i), float(lat_i + 1))
            col1, row1 = ~src.transform * (float(lon_i + 1), float(lat_i))
            c0 = max(0, int(round(min(col0, col1))))
            c1 = min(src.width, int(round(max(col0, col1))))
            r0 = max(0, int(round(min(row0, row1))))
            r1 = min(src.height, int(round(max(row0, row1))))
            if (c1 - c0) < 10 or (r1 - r0) < 10:
                return None
            arr = src.read(
                1,
                window=Window(c0, r0, c1 - c0, r1 - r0),
                out_shape=(out_h, out_w),
                resampling=Resampling.average,
            ).astype(np.float32)
            return arr * 0.01  # cm -> m
    except Exception:
        return None


def _apply_guarded_chm(dem: np.ndarray, wbm: np.ndarray, chm_m: np.ndarray | None) -> np.ndarray:
    """Apply `meta-canopy-curve-v1` strictly guarded by `(wbm == 0) & (dem > 0.25)` (Carbon B2)."""
    if chm_m is None:
        return dem
    apply = (wbm == 0) & np.isfinite(dem) & (dem > 0.25) & np.isfinite(chm_m) & (chm_m > 0.5)
    if not apply.any():
        return dem
    sub = np.interp(chm_m[apply], BM.META_CTR, BM.META_MED).astype(np.float32)
    out = dem.copy()
    out[apply] = np.maximum(out[apply] - sub, 0.0)
    return out


def fetch_cop_tile_bare_earth(
    tile_name: str,
    lat_i: int,
    lon_i: int,
    res_mode: str = "2s",
    chm_path: Path | None = None,
    retries: int = 4,
) -> dict | None:
    """Fetch one 1x1 deg Copernicus DEM + WBM COG at `1s` (native) or `2s` (OVERVIEW_LEVEL=0, native if |lat|>=60).

    Returns dict with float32 `dem`, uint8 `wbm`, `transform`, `crs` — with Meta CHM already applied cleanly!
    """
    dem_url = BM.COP_COG_URL.format(n=tile_name)
    wbm_name = tile_name.replace("_DEM", "_WBM")
    wbm_url = COP_WBM_URL.format(n=tile_name, w=wbm_name)
    use_ovr0 = (res_mode == "2s") and (abs(lat_i) < 60)

    for attempt in range(retries):
        try:
            with rasterio.Env(**GDAL_ENV):
                open_kw = {"OVERVIEW_LEVEL": 0} if use_ovr0 else {}
                with rasterio.open(dem_url, **open_kw) as ds:
                    dem = ds.read(1).astype(np.float32)
                    nod = ds.nodata
                    if nod is not None and np.isfinite(nod):
                        dem = np.where(dem == nod, np.nan, dem)
                    tf = ds.transform
                    crs = ds.crs
                    h, w = dem.shape

                try:
                    with rasterio.open(wbm_url, **open_kw) as ws:
                        if ws.shape == (h, w):
                            wbm = ws.read(1).astype(np.uint8)
                        else:
                            wbm = ws.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(np.uint8)
                except Exception:
                    # Fallback if AUXFILES WBM missing on rare tile: infer ocean from dem==0/NaN
                    wbm = np.where(~np.isfinite(dem), 1, 0).astype(np.uint8)

            if chm_path is not None and chm_path.is_file():
                chm_m = _read_chm_deg_from_file(chm_path, lat_i, lon_i, h, w)
                dem = _apply_guarded_chm(dem, wbm, chm_m)
            oc_src = (wbm == 1).astype(np.float32)
            lk_src = (wbm == 2).astype(np.float32)
            return {
                "dem": dem,
                "wbm": wbm,
                "oc_src": oc_src,
                "lk_src": lk_src,
                "has_oc": bool(oc_src.any()),
                "has_lk": bool(lk_src.any()),
                "transform": tf,
                "crs": crs,
            }
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    return None


def fetch_usgs_3dep_tile(lat_sw: int, lon_sw: int, retries: int = 4) -> dict | None:
    """Fetch one 1x1 deg USGS 3DEP 1/3\" float32 COG at OVERVIEW_LEVEL=0 (~20 m, 99.72% PSD)."""
    assert lat_sw <= 49, f"Refusing Alaska/lat>50 IFSAR tile ({lat_sw}, {lon_sw})!"
    tid = _usgs_tid(lat_sw + 1, lon_sw)
    url = USGS_3DEP_S3_URL.format(tid=tid)
    for attempt in range(retries):
        try:
            with rasterio.Env(**GDAL_ENV):
                with rasterio.open(url, OVERVIEW_LEVEL=0) as ds:
                    arr = ds.read(1).astype(np.float32)
                    nod = ds.nodata
                    if nod is not None and np.isfinite(nod):
                        arr = np.where(arr == nod, np.nan, arr)
                    arr = np.where(np.abs(arr) > 20000.0, np.nan, arr)
                    return {"dem": arr, "transform": ds.transform, "crs": ds.crs}
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    return None


def _needed_deg_tiles(lat: float, lon: float, n: int, dx: float = G.DX) -> list[tuple[int, int]]:
    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * dx
    west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", -half, -half, half, half, densify_pts=16)
    tiles = []
    for la in range(int(math.floor(south - 0.02)), int(math.floor(north + 0.02)) + 1):
        if la < -60 or la >= 85:
            continue
        for lo in range(int(math.floor(west - 0.02)), int(math.floor(east + 0.02)) + 1):
            lo_w = ((lo + 180) % 360) - 180
            tiles.append((la, lo_w))
    return tiles


def warp_tiles_to_laea_240(
    tiles_dict: dict[tuple[int, int], dict],
    etopo_ds,
    lat: float,
    lon: float,
    n: int = G.PAD_WIN,
    dx: float = G.DX,
    coastal_blend_cells: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Warp in-memory 1x1 deg bare-earth Cop + binary-split WBM tiles onto local LAEA 240 m grid.

    Returns `(h240, sea240, lake240)` float32 arrays of shape `(n, n)`, or `None` if land tiles missing.
    """
    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * dx
    dst_tf = from_origin(-half, half, dx, dx)
    needed = _needed_deg_tiles(lat, lon, n, dx)

    dem_sum = np.zeros((n, n), dtype=np.float64)
    dem_cnt = np.zeros((n, n), dtype=np.float64)
    oc_sum = np.zeros((n, n), dtype=np.float64)
    lk_sum = np.zeros((n, n), dtype=np.float64)
    wbm_cnt = np.zeros((n, n), dtype=np.float64)

    for key in needed:
        td = tiles_dict.get(key)
        if td is None:
            continue
        # 1. DEM with Resampling.average (CRITICAL: never bilinear!)
        d_buf = np.full((n, n), np.nan, dtype=np.float32)
        reproject(
            source=td["dem"], destination=d_buf,
            src_transform=td["transform"], src_crs=td["crs"], src_nodata=np.nan,
            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
            resampling=Resampling.average,
        )
        ok = np.isfinite(d_buf)
        dem_sum[ok] += d_buf[ok]
        dem_cnt[ok] += 1.0

        # 2. WBM binary-split BEFORE Resampling.average (Carbon B2: ocean=1, lake=2, rivers=3 excluded!)
        # Fast-path: if tile has zero ocean or zero lake pixels, skip that reproject (0.00e+00 bit-exact!)
        has_oc = td.get("has_oc", True)
        has_lk = td.get("has_lk", True)
        if has_oc:
            oc_src = td["oc_src"] if "oc_src" in td else (td["wbm"] == 1).astype(np.float32)
            oc_buf = np.full((n, n), np.nan, dtype=np.float32)
            reproject(
                source=oc_src, destination=oc_buf,
                src_transform=td["transform"], src_crs=td["crs"], src_nodata=np.nan,
                dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            oko = np.isfinite(oc_buf)
            oc_sum[oko] += np.clip(oc_buf[oko], 0.0, 1.0)
        if has_lk:
            lk_src = td["lk_src"] if "lk_src" in td else (td["wbm"] == 2).astype(np.float32)
            lk_buf = np.full((n, n), np.nan, dtype=np.float32)
            reproject(
                source=lk_src, destination=lk_buf,
                src_transform=td["transform"], src_crs=td["crs"], src_nodata=np.nan,
                dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            okl = np.isfinite(lk_buf)
            lk_sum[okl] += np.clip(lk_buf[okl], 0.0, 1.0)
        # Everywhere DEM was valid on this tile, WBM is valid (0 where skipped)
        wbm_cnt[ok] += 1.0

    cop_valid = dem_cnt > 0.0
    cop = np.where(cop_valid, dem_sum / np.maximum(dem_cnt, 1.0), np.nan)
    oc = np.where(wbm_cnt > 0.0, oc_sum / np.maximum(wbm_cnt, 1.0), np.nan)
    lk = np.where(wbm_cnt > 0.0, lk_sum / np.maximum(wbm_cnt, 1.0), 0.0)

    etopo = np.full((n, n), np.nan, dtype=np.float32)
    if isinstance(etopo_ds, dict):
        west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", -half, -half, half, half, densify_pts=12)
        arr_e = etopo_ds["arr"]
        tf_e = etopo_ds["transform"]
        H_e, W_e = arr_e.shape
        if west < -178.0 or east > 178.0:
            reproject(
                source=arr_e, destination=etopo,
                src_transform=tf_e, src_crs=etopo_ds["crs"], src_nodata=etopo_ds["nodata"],
                dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        else:
            col0, row0 = ~tf_e * (max(-180.0, west - 0.15), min(90.0, north + 0.15))
            col1, row1 = ~tf_e * (min(180.0, east + 0.15), max(-90.0, south - 0.15))
            c0 = max(0, int(math.floor(min(col0, col1))))
            c1 = min(W_e, int(math.ceil(max(col0, col1))))
            r0 = max(0, int(math.floor(min(row0, row1))))
            r1 = min(H_e, int(math.ceil(max(row0, row1))))
            sub_e = arr_e[r0:r1, c0:c1]
            sub_tf = tf_e * rasterio.Affine.translation(c0, r0)
            reproject(
                source=sub_e, destination=etopo,
                src_transform=sub_tf, src_crs=etopo_ds["crs"], src_nodata=etopo_ds["nodata"],
                dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
    else:
        reproject(
            source=rasterio.band(etopo_ds, 1), destination=etopo,
            src_transform=etopo_ds.transform, src_crs=etopo_ds.crs, src_nodata=etopo_ds.nodata,
            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    et64 = np.where(np.isfinite(etopo), etopo, 0.0).astype(np.float64)

    missing_land = (~cop_valid) & (et64 > 5.0)
    if float(missing_land.mean()) > 0.01:
        return None

    # Ocean mask: WBM ocean (code 1) where available, else open-ocean missing Cop with etopo <= 5 m
    sea_f = np.where(np.isfinite(oc), oc, np.where(et64 <= 5.0, 1.0, 0.0))
    sea_bool = (sea_f >= 0.5)
    cop_clean = np.where(cop_valid, cop, et64)

    if sea_bool.any():
        dist = ndimage.distance_transform_edt(sea_bool)
        w = np.clip((dist - 1.0) / max(float(coastal_blend_cells), 1.0), 0.0, 1.0)
        smooth_w = w * w * (3.0 - 2.0 * w)
        sea_elev = np.minimum(et64, 0.0) * smooth_w
        h_out = np.where(sea_bool, sea_elev, cop_clean)
    else:
        h_out = cop_clean

    h_out = np.where((~cop_valid) & (~sea_bool), et64, h_out)
    lk_out = np.where(sea_bool, 0.0, np.clip(lk, 0.0, 1.0))
    return h_out.astype(np.float32), sea_bool.astype(np.float32), lk_out.astype(np.float32)


def warp_lidar_to_laea_240(
    lid_tiles: dict[tuple[int, int], dict],
    lat: float,
    lon: float,
    n: int = G.PAD_WIN,
    dx: float = G.DX,
) -> np.ndarray | None:
    """Warp in-memory 1x1 deg USGS 3DEP float32 tiles onto exact local LAEA 240 m grid (`Resampling.average`)."""
    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * dx
    dst_tf = from_origin(-half, half, dx, dx)
    needed = _needed_deg_tiles(lat, lon, n, dx)

    dem_sum = np.zeros((n, n), dtype=np.float64)
    dem_cnt = np.zeros((n, n), dtype=np.float64)
    for key in needed:
        td = lid_tiles.get(key)
        if td is None:
            continue
        buf = np.full((n, n), np.nan, dtype=np.float32)
        reproject(
            source=td["dem"], destination=buf,
            src_transform=td["transform"], src_crs=td["crs"], src_nodata=np.nan,
            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
            resampling=Resampling.average,
        )
        ok = np.isfinite(buf)
        dem_sum[ok] += buf[ok]
        dem_cnt[ok] += 1.0

    valid_frac = float((dem_cnt > 0.0).mean())
    if valid_frac < 0.99:
        return None
    out = np.where(dem_cnt > 0.0, dem_sum / np.maximum(dem_cnt, 1.0), np.nan)
    if not np.isfinite(out).all():
        # Tiny <1% coastal/border NaN fill via nearest valid neighbor
        _, idx = ndimage.distance_transform_edt(~np.isfinite(out), return_indices=True)
        out = out[tuple(idx)]
    return out.astype(np.float32)


def _pack_one_window_dict(
    h240: np.ndarray,
    sea: np.ndarray,
    lake: np.ndarray,
    lat: float,
    lon: float,
    fam: str,
    bucket: str,
    source_is_lidar: float = 0.0,
    is_paired: bool = False,
) -> dict:
    c_sz = G.PAD_WIN // G.COARSE_FACTOR
    pm_c, ps_c = G.detrended_spread_240_to_plan(h240)
    sea_c = sea.reshape(c_sz, G.COARSE_FACTOR, c_sz, G.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float16)
    sea_frac = float((sea >= 0.5).mean())

    land = sea < 0.5
    if land.any():
        elev_mean = float(h240[land].mean())
        land_c = sea_c < 0.25
        spread_mean = float(ps_c[land_c].mean()) if land_c.any() else float(ps_c.mean())
    else:
        elev_mean = float(h240.mean())
        spread_mean = float(ps_c.mean())
    ice_like = bool(lat > 60.0 and elev_mean > 1000.0 and spread_mean < 10.0)

    h_min = float(h240.min())
    h_max = float(h240.max())
    step = max((h_max - h_min) / 65535.0, 1e-4)
    q = np.clip(np.rint((h240.astype(np.float64) - h_min) / step), 0, 65535).astype(np.uint16)
    quant_err = float(np.abs(q.astype(np.float64) * step + h_min - h240).max())
    deep_bits = np.packbits(((h240 < -50.0) & (sea >= 0.5)).ravel())
    lake_u8 = np.clip(np.rint(np.clip(lake, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    return {
        "q": q,
        "scale": np.array([h_min, step], dtype=np.float32),
        "pm_c": pm_c.astype(np.float32),
        "ps_c": ps_c.astype(np.float32),
        "sea_c": sea_c,
        "deep_bits": deep_bits,
        "lake_u8": lake_u8,
        "meta": {
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "family": fam,
            "bucket": bucket,
            "gt60": bool(lat > 60.0),
            "sea_frac": round(sea_frac, 4),
            "lake_frac": round(float((lake > 0.5).mean()), 4),
            "elev_mean_m": round(elev_mean, 1),
            "spread_mean_m": round(spread_mean, 2),
            "ice_like": ice_like,
            "quant_max_err_m": round(quant_err, 4),
            "source_is_lidar": float(source_is_lidar),
            "is_paired": bool(is_paired),
        },
    }


def _write_shard(shard_dir: Path, items: list[dict]) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / "h240_q.npy", np.stack([p["q"] for p in items]))
    np.save(shard_dir / "h240_scale.npy", np.stack([p["scale"] for p in items]))
    np.save(shard_dir / "plan_mean.npy", np.stack([p["pm_c"] for p in items]))
    np.save(shard_dir / "plan_spread.npy", np.stack([p["ps_c"] for p in items]))
    np.save(shard_dir / "sea_mask.npy", np.stack([p["sea_c"] for p in items]))
    np.save(shard_dir / "deep_sea_bits.npy", np.stack([p["deep_bits"] for p in items]))
    np.save(shard_dir / "lake240_u8.npy", np.stack([p["lake_u8"] for p in items]))
    (shard_dir / "meta.json").write_text(json.dumps([p["meta"] for p in items], indent=1) + "\n")


class _ChmCache:
    """On-demand local 10x10 deg Meta CHM LRU cache (zero redundant neighbor re-downloads!)."""

    def __init__(self, cache_dir: Path, meta_index: dict[tuple[int, int], tuple[str, int]],
                 keep_files: bool = False, max_files: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.meta_index = meta_index
        self.keep_files = keep_files
        self.max_files = max_files
        self._order: list[str] = []

    def ensure_blocks(self, blocks10: set[tuple[int, int]], workers: int = 2) -> dict[tuple[int, int], Path]:
        out: dict[tuple[int, int], Path] = {}
        to_dl: list[tuple[tuple[int, int], str, Path]] = []
        for b10 in sorted(blocks10):
            info = self.meta_index.get(b10)
            if info is None:
                continue
            fname, _ = info
            p = self.cache_dir / fname
            if p.is_file() and p.stat().st_size > 1024:
                out[b10] = p
                if fname in self._order:
                    self._order.remove(fname)
                self._order.append(fname)
            else:
                to_dl.append((b10, BM.META_URL_BASE + fname, p))

        def _dl(item):
            b10, url, p = item
            ok = BM._download_file(url, p, connections=8)
            return b10, (p if ok and p.is_file() else None)

        if to_dl:
            with ThreadPoolExecutor(max_workers=min(workers, len(to_dl))) as ex:
                for b10, p in ex.map(_dl, to_dl):
                    if p is not None:
                        out[b10] = p
                        if p.name in self._order:
                            self._order.remove(p.name)
                        self._order.append(p.name)
        return out

    def release_except(self, keep_blocks: set[tuple[int, int]]):
        if self.keep_files:
            return
        keep_names = {self.meta_index[b][0] for b in keep_blocks if b in self.meta_index}
        # Keep the `max_files` most recently used 10x10 CHM tiles so geographic sweep NEVER re-downloads neighbors!
        protected = keep_names | set(self._order[-self.max_files:])
        for p in self.cache_dir.glob("*.tif"):
            if p.name not in protected:
                p.unlink(missing_ok=True)
                if p.name in self._order:
                    self._order.remove(p.name)


# ---- Subcommand 1: Build expanded exam240_v2_fixture.npz (~160 windows, 50/50 val/test, native 1" + 3DEP LiDAR) ----

def build_exam240_v2(
    out_path: Path,
    etopo_path: Path,
    cache_dir: Path,
    workers: int = 24,
) -> Path:
    t0 = time.time()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    etopo_path = _ensure_etopo(etopo_path)

    print("Listing AWS Copernicus & Meta CHM & USGS 3DEP catalogs...", flush=True)
    cop_tiles = BM.list_cop_tiles()
    meta_index = BM.list_meta_chm_tiles()
    usgs_tiles = _list_usgs_conus_hi_pr_tiles()
    chm_cache = _ChmCache(cache_dir / "meta_chm", meta_index, keep_files=True)

    # Assemble 160 windows with strict deterministic 50/50 val/test split within EVERY block
    win_specs = []
    for block_name, target_n, _def_fam, gt60, has_lid, _is_cb, seeds in _EX2_BLOCK_SPECS:
        assert len(seeds) == target_n, f"Block {block_name} has {len(seeds)} != {target_n}"
        for local_i, (wname, lat, lon, fam, is_coast) in enumerate(seeds):
            assert G.excluded_from_training(lat, lon, buffer_km=0.0), f"{wname} ({lat},{lon}) outside HELD_BLOCKS!"
            split = "val" if (local_i % 2 == 0) else "test"
            win_specs.append({
                "idx": len(win_specs),
                "name": wname,
                "block": block_name,
                "lat": float(lat),
                "lon": float(lon),
                "family": fam,
                "gt60": bool(gt60),
                "has_lidar": bool(has_lid),
                "is_coastal": bool(is_coast),
                "split": split,
            })

    # Collect all unique 1 deg Cop & 3DEP tiles needed (including Alps 384x384 seam canvas)
    need_cop: set[tuple[int, int]] = set()
    need_lid: set[tuple[int, int]] = set()
    need_chm10: set[tuple[int, int]] = set()
    for ws in win_specs:
        ts = _needed_deg_tiles(ws["lat"], ws["lon"], n=448, dx=G.DX)
        for k in ts:
            if k in cop_tiles:
                need_cop.add(k)
                need_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))
            if ws["has_lidar"] and k in usgs_tiles:
                need_lid.add(k)
    for k in _needed_deg_tiles(46.55, 8.80, n=384, dx=G.DX):
        if k in cop_tiles:
            need_cop.add(k)
            need_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))

    print(f"exam240_v2: {len(win_specs)} windows | {len(need_cop)} native 1\" Cop tiles | "
          f"{len(need_lid)} 3DEP LiDAR tiles | {len(need_chm10)} Meta CHM 10-deg blocks", flush=True)

    # Process block-by-block so RAM stays bounded (< 8 GB even with native 1" tiles!)
    arrays: dict[str, np.ndarray] = {}
    metas: list[dict] = []
    psd_checks: list[float] = []

    by_block: dict[str, list[dict]] = {}
    for ws in win_specs:
        by_block.setdefault(ws["block"], []).append(ws)

    with rasterio.open(etopo_path) as eds:
        for bname, bspecs in by_block.items():
            b_cop = set()
            b_lid = set()
            b_chm10 = set()
            for ws in bspecs:
                for k in _needed_deg_tiles(ws["lat"], ws["lon"], n=448, dx=G.DX):
                    if k in cop_tiles:
                        b_cop.add(k)
                        b_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))
                    if ws["has_lidar"] and k in usgs_tiles:
                        b_lid.add(k)
            if bname == "alps_dolomites":
                for k in _needed_deg_tiles(46.55, 8.80, n=384, dx=G.DX):
                    if k in cop_tiles:
                        b_cop.add(k)
                        b_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))

            chm_paths = chm_cache.ensure_blocks(b_chm10, workers=4)
            cop_mem: dict[tuple[int, int], dict] = {}
            lid_mem: dict[tuple[int, int], dict] = {}

            def _get_cop(k):
                la, lo = k
                b10 = ((la // 10) * 10, (lo // 10) * 10)
                return k, fetch_cop_tile_bare_earth(cop_tiles[k], la, lo, res_mode="1s", chm_path=chm_paths.get(b10))

            with ThreadPoolExecutor(max_workers=min(workers, max(len(b_cop), 1))) as ex:
                for k, res in ex.map(_get_cop, sorted(b_cop)):
                    if res is not None:
                        cop_mem[k] = res

            if b_lid:
                with ThreadPoolExecutor(max_workers=min(workers, len(b_lid))) as ex:
                    for k, res in ex.map(lambda kk: (kk, fetch_usgs_3dep_tile(kk[0], kk[1])), sorted(b_lid)):
                        if res is not None:
                            lid_mem[k] = res

            for ws in bspecs:
                idx = ws["idx"]
                res = warp_tiles_to_laea_240(cop_mem, eds, ws["lat"], ws["lon"], n=448)
                assert res is not None, f"Failed to warp native 1\" Cop for {ws['name']} ({ws['lat']},{ws['lon']})"
                h448, sea448, lake448 = res
                c = G.COARSE_FACTOR
                pm_c, ps_c = G.detrended_spread_240_to_plan(h448)
                sm_c = sea448.reshape(448 // c, c, 448 // c, c).mean(axis=(1, 3))

                arrays[f"h448_{idx}"] = h448.astype(np.float32)
                arrays[f"truth240_{idx}"] = h448[96:352, 96:352].astype(np.float32)
                arrays[f"sea240_{idx}"] = sea448[96:352, 96:352].astype(np.float32)
                arrays[f"lake448_{idx}"] = np.clip(np.rint(lake448 * 255.0), 0, 255).astype(np.uint8)
                arrays[f"plan_mean56_{idx}"] = pm_c.astype(np.float32)
                arrays[f"plan_spread56_{idx}"] = ps_c.astype(np.float32)
                arrays[f"sea56_{idx}"] = sm_c.astype(np.float32)

                has_lid_ok = False
                if ws["has_lidar"]:
                    lid448 = warp_lidar_to_laea_240(lid_mem, ws["lat"], ws["lon"], n=448)
                    if lid448 is not None:
                        arrays[f"lidar_h448_{idx}"] = lid448.astype(np.float32)
                        arrays[f"lidar240_{idx}"] = lid448[96:352, 96:352].astype(np.float32)
                        has_lid_ok = True
                        r_psd = EX2._radial_psd_and_fft_corr(h448[96:352, 96:352], lid448[96:352, 96:352])["psd_048_070_ratio"]
                        psd_checks.append(r_psd)
                ws_out = {**ws, "has_lidar": has_lid_ok, "lake_frac": round(float((lake448 > 0.5).mean()), 4)}
                metas.append(ws_out)

            if bname == "alps_dolomites":
                sres = warp_tiles_to_laea_240(cop_mem, eds, 46.55, 8.80, n=384)
                assert sres is not None, "Failed to warp Alps 384x384 seam canvas"
                sh384, ssea384, slake384 = sres
                c = G.COARSE_FACTOR
                spm_c, sps_c = G.detrended_spread_240_to_plan(sh384)
                arrays["seam_truth384"] = sh384.astype(np.float32)
                arrays["seam_lake384"] = np.clip(np.rint(slake384 * 255.0), 0, 255).astype(np.uint8)
                arrays["seam_plan_mean48"] = spm_c.astype(np.float32)
                arrays["seam_plan_spread48"] = sps_c.astype(np.float32)
                arrays["seam_sea48"] = ssea384.reshape(384 // c, c, 384 // c, c).mean(axis=(1, 3)).astype(np.float32)

            print(f"  block {bname:24s}: {len(bspecs):2d} windows done (cop={len(cop_mem)}, lid={len(lid_mem)})", flush=True)
            del cop_mem, lid_mem
            gc.collect()

    # Dial blockout + 4 buyer maps (matching exam240_fixture.npz exact keys)
    yy, xx = np.mgrid[0:384, 0:384].astype(np.float64) * (G.DX / 1000.0)
    dial_h = 300.0 + 700.0 * np.exp(-((xx - 46.0) ** 2 + (yy - 46.0) ** 2) / (2.0 * 18.0 ** 2)) + 200.0 * np.sin(xx * 0.08) * np.cos(yy * 0.08)
    dial_pm, _ = G.detrended_spread_240_to_plan(dial_h)
    arrays["dial_plan_mean48"] = dial_pm.astype(np.float32)
    for bname, barr in EX2._make_buyer_maps().items():
        pm, ps = G.detrended_spread_240_to_plan(barr)
        arrays[f"{bname}_h448"] = barr
        arrays[f"{bname}_pm56"] = pm.astype(np.float32)
        arrays[f"{bname}_ps56"] = ps.astype(np.float32)

    metas.sort(key=lambda m: m["idx"])
    arrays["meta"] = np.array(json.dumps(metas))
    np.savez_compressed(out_path, **arrays)

    n_val = sum(1 for m in metas if m["split"] == "val")
    n_test = sum(1 for m in metas if m["split"] == "test")
    n_lid = sum(1 for m in metas if m["has_lidar"])
    med_psd = float(np.median(psd_checks)) if psd_checks else 0.0
    print(f"Built {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s | "
          f"total={len(metas)} (val={n_val}, test={n_test}, lidar={n_lid}) | "
          f"Cop1s_vs_3DEP_psd_048_070_med={med_psd:.4f}", flush=True)
    assert med_psd >= 0.88, f"Raw Cop1s vs 3DEP PSD unexpectedly low: {med_psd:.4f}"
    return out_path


# ---- Subcommand 2: Global 2" Bare-Earth G2 Training Pack (~30,000 windows, grouped by 10x10 block) ----

def _generate_global_g2_candidates(
    n_target: int,
    cop_tiles: dict[tuple[int, int], str],
    etopo_path: Path,
    seed: int = 202602,
) -> list[tuple[float, float, str, str]]:
    """Generate stratified global candidate windows strictly clearing all 11 HELD_BLOCKS via exact LAEA check."""
    rng = np.random.default_rng(seed)
    anchors = PD._load_named_family_anchors()
    # Filter anchors with exact LAEA footprint exclusion too!
    for fam in list(anchors.keys()):
        kept = [
            (la, lo) for la, lo in anchors[fam]
            if not G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0)
        ]
        if kept:
            anchors[fam] = kept
        else:
            anchors.pop(fam, None)

    with rasterio.open(etopo_path) as eds:
        et = eds.read(1, out_shape=(180, 360), resampling=Resampling.average)
    et_cop = et[5:150, :]  # [85N..-60S]
    has_sea = ndimage.minimum_filter(et_cop, size=3) < -5.0
    has_land = ndimage.maximum_filter(et_cop, size=3) > 5.0

    land_le60, coast_le60, land_gt60 = [], [], []
    for (la_i, lo_i) in cop_tiles:
        la = float(la_i) + 0.5
        lo = float(lo_i) + 0.5
        if la < -57.0 or la > 83.0:
            continue
        if G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0):
            continue
        if la > 60.0:
            land_gt60.append((la, lo))
        else:
            r = int(round(84.5 - la))
            c = int(round(lo + 179.5))
            if 0 <= r < 145 and 0 <= c < 360 and has_sea[r, c] and has_land[r, c]:
                coast_le60.append((la, lo))
            else:
                land_le60.append((la, lo))

    ocean_pts = []
    lats_e = np.arange(89.5, -90.0, -1.0)
    lons_c = np.arange(-179.5, 180.0, 1.0)
    for r in range(180):
        la = float(lats_e[r])
        if la < -57.0 or la > 72.0:
            continue
        for c in range(360):
            lo = float(lons_c[c])
            if -4500.0 <= float(et[r, c]) <= -60.0 and not G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0):
                ocean_pts.append((la, lo))

    total_anchors = sum(len(v) for v in anchors.values())
    max_per_anchor = 18
    fam_frac = min(0.50, (total_anchors * max_per_anchor) / max(float(n_target), 1.0)) if n_target >= 1000 else 0.50
    n_fam = int(round(n_target * fam_frac))
    n_gt60 = int(round(n_target * 0.14))
    n_ocean = int(round(n_target * 0.11))
    n_glob = n_target - n_fam - n_gt60 - n_ocean

    # Oversample slightly (1.35x) to account for coastal/ice rejections while keeping unique 1-deg tiles compact (~5k!)
    jobs: list[tuple[float, float, str, str]] = []
    fam_names = sorted(anchors.keys())
    fam_w = np.array([math.sqrt(len(anchors[f])) for f in fam_names], dtype=np.float64)
    fam_w /= fam_w.sum()

    def _ok(la: float, lo: float) -> bool:
        return (
            -57.0 <= la <= 83.0
            and not G.excluded_from_training(la, lo, buffer_km=50.0)
            and not G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=0.0, margin_km=50.0)
            and not G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0)
        )

    for fam in rng.choice(fam_names, size=int(n_fam * 1.06), p=fam_w):
        pts = anchors[str(fam)]
        la0, lo0 = pts[int(rng.integers(0, len(pts)))]
        la = float(np.clip(la0 + rng.uniform(-0.35, 0.35), -57.0, 83.0))
        lo = float(((lo0 + rng.uniform(-0.35, 0.35) + 180.0) % 360.0) - 180.0)
        if _ok(la, lo):
            jobs.append((la, lo, str(fam), "family"))

    # Select a compact subset of ~2,600 unique global <=60 deg tiles + ~700 >60 deg tiles (cos-weighted)
    # and place ~3-5 jittered samples per selected tile so total unique 1-deg AWS fetches stays ~4,500-5,500!
    def _pick_clustered(pts: list[tuple[float, float]], target_cnt: int, bucket: str, max_unique_tiles: int):
        if not pts or target_cnt <= 0:
            return
        w = PD._cos_weights(pts)
        n_sel_tiles = min(len(pts), max_unique_tiles)
        chosen_idx = rng.choice(len(pts), size=n_sel_tiles, replace=False, p=w)
        sub_pts = [pts[int(i)] for i in chosen_idx]
        for idx in rng.integers(0, len(sub_pts), size=target_cnt):
            la0, lo0 = sub_pts[int(idx)]
            la = float(np.clip(la0 + rng.uniform(-0.38, 0.38), -57.0, 83.0))
            lo = float(((lo0 + rng.uniform(-0.38, 0.38) + 180.0) % 360.0) - 180.0)
            if _ok(la, lo):
                jobs.append((la, lo, "", bucket))

    _pick_clustered(coast_le60, int(n_glob * 0.50), "global_le60", max_unique_tiles=900)
    _pick_clustered(land_le60, int(n_glob * 0.60), "global_le60", max_unique_tiles=2000)
    _pick_clustered(land_gt60, int(n_gt60 * 1.45), "gt60", max_unique_tiles=800)
    _pick_clustered(ocean_pts, int(n_ocean * 1.15), "ocean", max_unique_tiles=1200)
    return jobs


def pack_g2_global(
    out_dir: Path,
    n_target: int,
    etopo_path: Path,
    cache_dir: Path,
    shard_size: int = 1024,
    workers: int = 48,
    seed: int = 202602,
    block_start: int = 0,
    block_end: int = 0,
    shard_prefix: str = "shard_",
    skip_ocean: bool = False,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etopo_path = _ensure_etopo(etopo_path)

    cop_tiles = BM.list_cop_tiles()
    meta_index = BM.list_meta_chm_tiles()
    chm_cache = _ChmCache(cache_dir / "meta_chm", meta_index, keep_files=False)

    jobs = _generate_global_g2_candidates(n_target, cop_tiles, etopo_path, seed=seed)
    # Keep ocean strictly at 11% quota, while allowing ALL pre-balanced land blocks (-57..+83) to complete
    # with ZERO south-to-north cutoff (candidates are already sized to ~1.0x n_target after coastal/ice filtering!).
    quotas = {
        "family": 10**9,
        "global_le60": 10**9,
        "gt60": 10**9,
        "ocean": 0 if skip_ocean else int(round(n_target * 0.11)),
    }
    ice_cap = max(1, int(math.floor(0.018 * n_target)))

    # Separate fast in-RAM ocean jobs from land 10x10 blocks (geographic row-major order maximizes CHM LRU hits!)
    ocean_jobs = [] if skip_ocean else [j for j in jobs if j[3] == "ocean"]
    land_jobs = [j for j in jobs if j[3] != "ocean"]
    blocks: dict[tuple[int, int], list[tuple[float, float, str, str]]] = {}
    for j in land_jobs:
        b10 = (int(math.floor(j[0] / 10.0)) * 10, int(math.floor(j[1] / 10.0)) * 10)
        blocks.setdefault(b10, []).append(j)
    all_blocks = sorted(blocks.keys())
    b_lo = max(0, int(block_start))
    b_hi = len(all_blocks) if int(block_end) <= 0 else min(len(all_blocks), int(block_end))
    block_order = all_blocks[b_lo:b_hi]
    rng = np.random.default_rng(seed + 1 + b_lo)

    # Check resume state
    done_blocks_file = out_dir / f".done_global_blocks_{shard_prefix}{b_lo}_{b_hi}.json"
    if not done_blocks_file.is_file() and (out_dir / ".done_global_blocks.json").is_file() and shard_prefix == "shard_" and b_lo == 0:
        done_blocks_file = out_dir / ".done_global_blocks.json"
    done_blocks: set[tuple[int, int]] = set()
    if done_blocks_file.is_file():
        done_blocks = {tuple(x) for x in json.loads(done_blocks_file.read_text())}

    existing_shards = sorted(out_dir.glob(f"{shard_prefix}[0-9][0-9][0-9][0-9]"))
    shard_idx = len(existing_shards)
    counts = {b: 0 for b in quotas}
    ice_count = 0
    total_written = 0
    for sd in existing_shards:
        ms = json.loads((sd / "meta.json").read_text())
        for m in ms:
            b = m.get("bucket", "global_le60")
            if b in counts:
                counts[b] += 1
            if m.get("ice_like"):
                ice_count += 1
            total_written += 1

    print(f"pack_g2_global: target={n_target} | slice=[{b_lo}:{b_hi}]/{len(all_blocks)} blocks (prefix={shard_prefix}) | "
          f"ocean={len(ocean_jobs)} | resuming from {total_written} written ({shard_idx} shards)", flush=True)

    buf: list[dict] = []
    tiles_fetched_total = 0
    warp_threads = min(12, max(4, os.cpu_count() or 8))

    # Load ETOPO 2022 60s into RAM ONCE (~933 MB) for lock-free parallel LAEA warping!
    with rasterio.open(etopo_path) as eds:
        etopo_mem = {"arr": eds.read(1).astype(np.float32), "transform": eds.transform, "crs": eds.crs, "nodata": eds.nodata}

    # 1. Fast 1-shot parallel ocean batch (~5-10s for 3,300 ocean windows!)
    if counts["ocean"] < quotas["ocean"] and ocean_jobs:
        rng.shuffle(ocean_jobs)
        need_oc = quotas["ocean"] - counts["ocean"]

        def _warp_ocean(job):
            la, lo, fam, bkt = job
            res = warp_tiles_to_laea_240({}, etopo_mem, la, lo, n=G.PAD_WIN)
            if res is None:
                return None
            h240, sea, lake = res
            if float((sea >= 0.5).mean()) < 0.85 or float(h240.min()) > -20.0:
                return None
            return _pack_one_window_dict(h240, sea, lake, la, lo, fam, bkt, source_is_lidar=0.0, is_paired=False)

        with ThreadPoolExecutor(max_workers=warp_threads) as ex:
            for item in ex.map(_warp_ocean, ocean_jobs[:int(need_oc * 1.25)]):
                if item is None:
                    continue
                counts["ocean"] += 1
                buf.append(item)
                if len(buf) >= shard_size:
                    _write_shard(out_dir / f"{shard_prefix}{shard_idx:04d}", buf[:shard_size])
                    total_written += shard_size
                    buf = buf[shard_size:]
                    shard_idx += 1
                if counts["ocean"] >= quotas["ocean"]:
                    break
        print(f"  [ocean batch] done: ocean={counts['ocean']}/{quotas['ocean']} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Geographic row-major sweep over land 10x10 blocks (maximizes CHM LRU reuse + parallel LAEA warp!)
    # Process ALL land blocks to completion so northern latitudes (+48..+83) are NEVER truncated!
    for bi, b10 in enumerate(block_order):
        if b10 in done_blocks:
            continue
        bjobs = [j for j in blocks[b10] if counts.get(j[3], 0) < quotas.get(j[3], 0)]
        if not bjobs:
            done_blocks.add(b10)
            continue

        b_cop: set[tuple[int, int]] = set()
        b_chm10: set[tuple[int, int]] = set()
        for la, lo, _, _ in bjobs:
            for k in _needed_deg_tiles(la, lo, n=G.PAD_WIN, dx=G.DX):
                if k in cop_tiles:
                    b_cop.add(k)
                    b_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))

        chm_paths = chm_cache.ensure_blocks(b_chm10, workers=2)
        cop_mem: dict[tuple[int, int], dict] = {}
        if b_cop:
            def _get_cop(k):
                la_i, lo_i = k
                c10 = ((la_i // 10) * 10, (lo_i // 10) * 10)
                return k, fetch_cop_tile_bare_earth(cop_tiles[k], la_i, lo_i, res_mode="2s", chm_path=chm_paths.get(c10))

            with ThreadPoolExecutor(max_workers=min(workers, len(b_cop))) as ex:
                for k, res in ex.map(_get_cop, sorted(b_cop)):
                    if res is not None:
                        cop_mem[k] = res
            tiles_fetched_total += len(cop_mem)

        rng.shuffle(bjobs)

        def _warp_land(job):
            la, lo, fam, bkt = job
            res = warp_tiles_to_laea_240(cop_mem, etopo_mem, la, lo, n=G.PAD_WIN)
            if res is None:
                return None
            h240, sea, lake = res
            if float((sea >= 0.5).mean()) >= 0.85:
                return None
            return _pack_one_window_dict(h240, sea, lake, la, lo, fam, bkt, source_is_lidar=0.0, is_paired=False)

        kept_b = 0
        with ThreadPoolExecutor(max_workers=warp_threads) as ex:
            for item in ex.map(_warp_land, bjobs):
                if item is None:
                    continue
                bkt = item["meta"]["bucket"]
                if counts[bkt] >= quotas[bkt]:
                    continue
                if item["meta"]["ice_like"]:
                    if ice_count >= ice_cap:
                        continue
                    ice_count += 1
                counts[bkt] += 1
                buf.append(item)
                kept_b += 1
                if len(buf) >= shard_size:
                    _write_shard(out_dir / f"{shard_prefix}{shard_idx:04d}", buf[:shard_size])
                    total_written += shard_size
                    buf = buf[shard_size:]
                    shard_idx += 1

        done_blocks.add(b10)
        done_blocks_file.write_text(json.dumps([list(x) for x in sorted(done_blocks)]))
        del cop_mem
        chm_cache.release_except(set())
        gc.collect()
        print(f"  [block {bi+1:3d}/{len(block_order)} {b10}] kept={kept_b:3d} total={total_written+len(buf):5d}/{n_target} "
              f"tiles={tiles_fetched_total} counts={counts} ({time.time()-t0:.0f}s)", flush=True)

    if buf:
        _write_shard(out_dir / f"{shard_prefix}{shard_idx:04d}", buf)
        total_written += len(buf)
        shard_idx += 1

    summary = {
        "n_written": total_written,
        "n_shards": shard_idx,
        "counts": counts,
        "ice_count": ice_count,
        "tiles_fetched": tiles_fetched_total,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "global_pack_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("pack_g2_global DONE:", json.dumps(summary), flush=True)
    return summary


# ---- Subcommand 3: Co-Registered Paired Bare-Earth LiDAR + 2" Cop Shards (ZERO Alaska IFSAR!) ----

def pack_g2_paired_lidar(
    out_dir: Path,
    n_pairs: int,
    etopo_path: Path,
    cache_dir: Path,
    shard_size: int = 1024,
    workers: int = 28,
    seed: int = 202603,
) -> dict:
    """Pack `n_pairs` co-registered locations (2 * n_pairs windows: 50% 3DEP LiDAR, 50% 2" bare-earth Cop).

    Writes shards as `shard_pair_XXXX` under `out_dir` (auto-discovered by `G2ShardDataset`!).
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etopo_path = _ensure_etopo(etopo_path)

    cop_tiles = BM.list_cop_tiles()
    meta_index = BM.list_meta_chm_tiles()
    usgs_tiles = _list_usgs_conus_hi_pr_tiles()
    chm_cache = _ChmCache(cache_dir / "meta_chm", meta_index, keep_files=False)

    # Verify ZERO Alaska lat > 50 tiles in usgs_tiles!
    assert all(la <= 49 for (la, _) in usgs_tiles), "BUG: lat > 49 tile slipped into USGS list!"
    print(f"pack_g2_paired_lidar: {len(usgs_tiles)} CONUS+HI+PR 3DEP tiles (0 Alaska IFSAR!), target={n_pairs} pairs", flush=True)

    # Load named family anchors falling inside CONUS+HI+PR so paired LiDAR windows also carry accurate family labels
    anchors = PD._load_named_family_anchors()
    conus_anchors: list[tuple[float, float, str]] = []
    for fam, pts in anchors.items():
        for la, lo in pts:
            if (int(math.floor(la)), int(math.floor(lo))) in usgs_tiles:
                conus_anchors.append((la, lo, fam))

    def _ok_pair(la: float, lo: float) -> bool:
        if la > 49.6:
            return False
        if G.excluded_from_training(la, lo, buffer_km=50.0):
            return False
        if G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=0.0, margin_km=50.0):
            return False
        if G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0):
            return False
        # Require all 4 corners of 76.8 km box to have USGS 3DEP tiles available
        needed = _needed_deg_tiles(la, lo, n=G.PAD_WIN, dx=G.DX)
        return all((k in usgs_tiles and k in cop_tiles) for k in needed)

    rng = np.random.default_rng(seed)
    cands: list[tuple[float, float, str]] = []

    # 1. Explicit bare-sand aeolian dune oversampling (~90 locations!)
    for la0, lo0, fam in CONUS_DUNE_ANCHORS:
        for _ in range(7):
            la = la0 + float(rng.uniform(-0.22, 0.22))
            lo = lo0 + float(rng.uniform(-0.22, 0.22))
            if _ok_pair(la, lo):
                cands.append((la, lo, fam))

    # 2. Named CONUS landform anchors (~300 locations)
    rng.shuffle(conus_anchors)
    for la0, lo0, fam in conus_anchors:
        for _ in range(3):
            la = la0 + float(rng.uniform(-0.25, 0.25))
            lo = lo0 + float(rng.uniform(-0.25, 0.25))
            if _ok_pair(la, lo):
                cands.append((la, lo, fam))

    # 3. Uniformly tiled coverage across all eligible CONUS+HI+PR 3DEP tiles (center + 2 half-stride offsets)
    valid_tiles = sorted(usgs_tiles)
    rng.shuffle(valid_tiles)
    for la_i, lo_i in valid_tiles:
        for dlat, dlon in ((0.5, 0.5), (0.25, 0.75), (0.75, 0.25)):
            la = float(la_i) + dlat + float(rng.uniform(-0.08, 0.08))
            lo = float(lo_i) + dlon + float(rng.uniform(-0.08, 0.08))
            if _ok_pair(la, lo):
                cands.append((la, lo, ""))

    # Deduplicate close candidates (>= 0.15 deg apart, keeping explicit dune & named anchors first)
    picked_cands: list[tuple[float, float, str]] = []
    seen_grid: set[tuple[int, int]] = set()
    for la, lo, fam in cands:
        key = (int(round(la * 6.0)), int(round(lo * 6.0)))
        if key in seen_grid:
            continue
        seen_grid.add(key)
        picked_cands.append((la, lo, fam))
        if len(picked_cands) >= int(n_pairs * 1.25):
            break

    # Group by 10x10 block so each 3DEP + Cop tile is fetched once!
    blocks: dict[tuple[int, int], list[tuple[float, float, str]]] = {}
    for c in picked_cands:
        b10 = (int(math.floor(c[0] / 10.0)) * 10, int(math.floor(c[1] / 10.0)) * 10)
        blocks.setdefault(b10, []).append(c)

    print(f"pack_g2_paired_lidar: {len(picked_cands)} eligible locations across {len(blocks)} 10x10 blocks "
          f"(dunes={sum(1 for x in picked_cands if x[2]=='sand_sea')})", flush=True)

    buf: list[dict] = []
    shard_idx = 0
    pairs_written = 0
    psd_ratios: list[float] = []

    with rasterio.open(etopo_path) as eds:
        etopo_mem = {"arr": eds.read(1).astype(np.float32), "transform": eds.transform, "crs": eds.crs, "nodata": eds.nodata}
    warp_threads = min(12, max(4, os.cpu_count() or 8))

    for bi, b10 in enumerate(sorted(blocks.keys())):
        if pairs_written + len(buf) // 2 >= n_pairs:
            break
        bjobs = blocks[b10]
        b_tiles: set[tuple[int, int]] = set()
        b_chm10: set[tuple[int, int]] = set()
        for la, lo, _ in bjobs:
            for k in _needed_deg_tiles(la, lo, n=G.PAD_WIN, dx=G.DX):
                if k in usgs_tiles and k in cop_tiles:
                    b_tiles.add(k)
                    b_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))

        chm_paths = chm_cache.ensure_blocks(b_chm10, workers=2)
        cop_mem: dict[tuple[int, int], dict] = {}
        lid_mem: dict[tuple[int, int], dict] = {}

        def _get_cop(k):
            la_i, lo_i = k
            c10 = ((la_i // 10) * 10, (lo_i // 10) * 10)
            return k, fetch_cop_tile_bare_earth(cop_tiles[k], la_i, lo_i, res_mode="2s", chm_path=chm_paths.get(c10))

        with ThreadPoolExecutor(max_workers=min(workers, max(len(b_tiles), 1))) as ex:
            for k, res in ex.map(_get_cop, sorted(b_tiles)):
                if res is not None:
                    cop_mem[k] = res
        with ThreadPoolExecutor(max_workers=min(workers, max(len(b_tiles), 1))) as ex:
            for k, res in ex.map(lambda kk: (kk, fetch_usgs_3dep_tile(kk[0], kk[1])), sorted(b_tiles)):
                if res is not None:
                    lid_mem[k] = res

        def _warp_pair(job):
            la, lo, fam = job
            cres = warp_tiles_to_laea_240(cop_mem, etopo_mem, la, lo, n=G.PAD_WIN)
            if cres is None:
                return None
            h_cop, sea, lake = cres
            if float((sea >= 0.5).mean()) >= 0.85:
                return None
            h_lid = warp_lidar_to_laea_240(lid_mem, la, lo, n=G.PAD_WIN)
            if h_lid is None:
                return None
            if (sea >= 0.5).any():
                h_lid = np.where(sea >= 0.5, h_cop, h_lid)
            diff_std = float(np.std((h_lid - h_cop)[sea < 0.5]))
            if diff_std > 60.0:
                return None
            r_p = EX2._radial_psd_and_fft_corr(h_cop[32:288, 32:288], h_lid[32:288, 32:288])["psd_048_070_ratio"]
            return (
                _pack_one_window_dict(h_lid, sea, lake, la, lo, fam, "paired_lidar", source_is_lidar=1.0, is_paired=True),
                _pack_one_window_dict(h_cop, sea, lake, la, lo, fam, "paired_cop", source_is_lidar=0.0, is_paired=True),
                r_p,
            )

        kept_b = 0
        with ThreadPoolExecutor(max_workers=warp_threads) as ex:
            for out_p in ex.map(_warp_pair, bjobs):
                if out_p is None:
                    continue
                if pairs_written + len(buf) // 2 >= n_pairs:
                    break
                it_l, it_c, r_p = out_p
                if len(psd_ratios) < 200:
                    psd_ratios.append(r_p)
                buf.append(it_l)
                buf.append(it_c)
                kept_b += 1
                if len(buf) >= shard_size:
                    _write_shard(out_dir / f"shard_pair_{shard_idx:04d}", buf[:shard_size])
                    pairs_written += shard_size // 2
                    buf = buf[shard_size:]
                    shard_idx += 1

        del cop_mem, lid_mem
        chm_cache.release_except(set())
        gc.collect()
        print(f"  [pair block {bi+1:2d}/{len(blocks)} {b10}] kept_pairs={kept_b:3d} total_pairs={pairs_written+len(buf)//2}/{n_pairs} "
              f"({time.time()-t0:.0f}s)", flush=True)

    if buf:
        _write_shard(out_dir / f"shard_pair_{shard_idx:04d}", buf)
        pairs_written += len(buf) // 2
        shard_idx += 1

    summary = {
        "n_pairs": pairs_written,
        "n_windows": pairs_written * 2,
        "n_pair_shards": shard_idx,
        "cop2s_vs_3dep_psd_048_070_med": round(float(np.median(psd_ratios)), 4) if psd_ratios else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "paired_lidar_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("pack_g2_paired_lidar DONE:", json.dumps(summary), flush=True)
    return summary


def pack_g2_canyon_lidar(
    out_dir: Path,
    n_pairs: int,
    etopo_path: Path,
    cache_dir: Path,
    shard_size: int = 1024,
    workers: int = 32,
    seed: int = 202609,
) -> dict:
    """Pack `n_pairs` targeted non-held CONUS bare-earth 3DEP LiDAR + 2\" Cop canyon/mesa/badlands pairs
    as `shard_canyon_XXXX` under `out_dir` (auto-discovered by `G2ShardDataset`!)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etopo_path = _ensure_etopo(etopo_path)

    cop_tiles = BM.list_cop_tiles()
    meta_index = BM.list_meta_chm_tiles()
    usgs_tiles = _list_usgs_conus_hi_pr_tiles()
    chm_cache = _ChmCache(cache_dir / "meta_chm", meta_index, keep_files=False)

    assert all(la <= 49 for (la, _) in usgs_tiles), "BUG: lat > 49 tile slipped into USGS list!"

    def _ok_pair(la: float, lo: float) -> bool:
        if la > 49.6:
            return False
        if G.excluded_from_training(la, lo, buffer_km=50.0):
            return False
        if G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=0.0, margin_km=50.0):
            return False
        if G.footprint_excluded_from_training(la, lo, half_side_km=38.4, azimuth_deg=45.0, margin_km=50.0):
            return False
        needed = _needed_deg_tiles(la, lo, n=G.PAD_WIN, dx=G.DX)
        return all((k in usgs_tiles and k in cop_tiles) for k in needed)

    rng = np.random.default_rng(seed)
    cands: list[tuple[float, float, str]] = []
    # Dense jittered sampling around each non-held canyon/mesa/badlands/gorge anchor (up to 36 offsets per anchor)
    for la0, lo0, fam in CONUS_CANYON_MESA_ANCHORS:
        for _ in range(42):
            la = la0 + float(rng.uniform(-0.45, 0.45))
            lo = lo0 + float(rng.uniform(-0.45, 0.45))
            if _ok_pair(la, lo):
                cands.append((la, lo, fam))

    # Deduplicate to >= ~0.08 deg (~9 km) spacing so every window gives fresh canyon/rim shifts without exact dupes
    rng.shuffle(cands)
    picked_cands: list[tuple[float, float, str]] = []
    seen_grid: set[tuple[int, int]] = set()
    for la, lo, fam in cands:
        key = (int(round(la * 12.0)), int(round(lo * 12.0)))
        if key in seen_grid:
            continue
        seen_grid.add(key)
        picked_cands.append((la, lo, fam))
        if len(picked_cands) >= int(n_pairs * 1.25):
            break

    blocks: dict[tuple[int, int], list[tuple[float, float, str]]] = {}
    for c in picked_cands:
        b10 = (int(math.floor(c[0] / 10.0)) * 10, int(math.floor(c[1] / 10.0)) * 10)
        blocks.setdefault(b10, []).append(c)

    print(f"pack_g2_canyon_lidar: {len(picked_cands)} eligible canyon/mesa locations across {len(blocks)} 10x10 blocks (target={n_pairs} pairs)", flush=True)
    buf: list[dict] = []
    shard_idx = 0
    pairs_written = 0

    with rasterio.open(etopo_path) as eds:
        etopo_mem = {"arr": eds.read(1).astype(np.float32), "transform": eds.transform, "crs": eds.crs, "nodata": eds.nodata}
    warp_threads = min(12, max(4, os.cpu_count() or 8))

    for bi, b10 in enumerate(sorted(blocks.keys())):
        if pairs_written + len(buf) // 2 >= n_pairs:
            break
        bjobs = blocks[b10]
        b_tiles: set[tuple[int, int]] = set()
        b_chm10: set[tuple[int, int]] = set()
        for la, lo, _ in bjobs:
            for k in _needed_deg_tiles(la, lo, n=G.PAD_WIN, dx=G.DX):
                if k in usgs_tiles and k in cop_tiles:
                    b_tiles.add(k)
                    b_chm10.add(((k[0] // 10) * 10, (k[1] // 10) * 10))
        chm_paths = chm_cache.ensure_blocks(b_chm10, workers=2)
        cop_mem: dict[tuple[int, int], dict] = {}
        lid_mem: dict[tuple[int, int], dict] = {}

        def _get_cop(k):
            la_i, lo_i = k
            c10 = ((la_i // 10) * 10, (lo_i // 10) * 10)
            return k, fetch_cop_tile_bare_earth(cop_tiles[k], la_i, lo_i, res_mode="2s", chm_path=chm_paths.get(c10))

        with ThreadPoolExecutor(max_workers=min(workers, max(len(b_tiles), 1))) as ex:
            for k, res in ex.map(_get_cop, sorted(b_tiles)):
                if res is not None:
                    cop_mem[k] = res
        with ThreadPoolExecutor(max_workers=min(workers, max(len(b_tiles), 1))) as ex:
            for k, res in ex.map(lambda kk: (kk, fetch_usgs_3dep_tile(kk[0], kk[1])), sorted(b_tiles)):
                if res is not None:
                    lid_mem[k] = res

        def _warp_pair(job):
            la, lo, fam = job
            cres = warp_tiles_to_laea_240(cop_mem, etopo_mem, la, lo, n=G.PAD_WIN)
            if cres is None:
                return None
            h_cop, sea, lake = cres
            if float((sea >= 0.5).mean()) >= 0.85:
                return None
            h_lid = warp_lidar_to_laea_240(lid_mem, la, lo, n=G.PAD_WIN)
            if h_lid is None:
                return None
            if (sea >= 0.5).any():
                h_lid = np.where(sea >= 0.5, h_cop, h_lid)
            if float(np.std((h_lid - h_cop)[sea < 0.5])) > 60.0:
                return None
            return (
                _pack_one_window_dict(h_lid, sea, lake, la, lo, fam, "paired_lidar", source_is_lidar=1.0, is_paired=True),
                _pack_one_window_dict(h_cop, sea, lake, la, lo, fam, "paired_cop", source_is_lidar=0.0, is_paired=True),
            )

        kept_b = 0
        with ThreadPoolExecutor(max_workers=warp_threads) as ex:
            for out_p in ex.map(_warp_pair, bjobs):
                if out_p is None:
                    continue
                if pairs_written + len(buf) // 2 >= n_pairs:
                    break
                buf.append(out_p[0])
                buf.append(out_p[1])
                kept_b += 1
                if len(buf) >= shard_size:
                    _write_shard(out_dir / f"shard_canyon_{shard_idx:04d}", buf[:shard_size])
                    pairs_written += shard_size // 2
                    buf = buf[shard_size:]
                    shard_idx += 1

        del cop_mem, lid_mem
        chm_cache.release_except(set())
        gc.collect()
        print(f"  [canyon block {bi+1:2d}/{len(blocks)} {b10}] kept_pairs={kept_b:3d} total_pairs={pairs_written+len(buf)//2}/{n_pairs} ({time.time()-t0:.0f}s)", flush=True)

    if buf:
        _write_shard(out_dir / f"shard_canyon_{shard_idx:04d}", buf)
        pairs_written += len(buf) // 2
        shard_idx += 1

    summary = {"n_pairs": pairs_written, "n_windows": pairs_written * 2, "n_canyon_shards": shard_idx, "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "canyon_lidar_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("pack_g2_canyon_lidar DONE:", json.dumps(summary), flush=True)
    return summary


# ---- Subcommand 4: Global 4" (900 px/deg, 0.25 m uint16) Bare-Earth + WBM Mosaic + exam960_v2_fixture.npz ----

def build_cop120_and_exam960_v2(
    out_dir: Path,
    etopo_path: Path,
    cache_dir: Path,
    workers: int = 28,
) -> tuple[Path, Path]:
    """Build global 4\" (900 px/deg, 0.25 m uint16 scale=0.25 offset=-1000 nodata=0) bare-earth + WBM mosaic
    and centered `exam960_v2_fixture.npz` (zero block overhangs!)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etopo_path = _ensure_etopo(etopo_path)

    dem_tif = out_dir / "cop120_global_dm.tif"
    wbm_tif = out_dir / "cop120_wbm.tif"
    ex9_path = out_dir / "exam960_v2_fixture.npz"

    ppd = 900  # 4 arcsec (~123 m equator)
    lat_min, lat_max = -60, 85
    lon_min, lon_max = -180, 180
    H = (lat_max - lat_min) * ppd
    W = (lon_max - lon_min) * ppd
    tf = from_origin(float(lon_min), float(lat_max), 1.0 / ppd, 1.0 / ppd)

    cop_tiles = BM.list_cop_tiles()
    meta_index = BM.list_meta_chm_tiles()
    chm_cache = _ChmCache(cache_dir / "meta_chm", meta_index, keep_files=False)

    # Group all Copernicus tiles by 10x10 deg block
    by_b10: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for (la, lo), name in cop_tiles.items():
        if lat_min <= la < lat_max and lon_min <= lo < lon_max:
            b10 = ((la // 10) * 10, (lo // 10) * 10)
            by_b10.setdefault(b10, []).append((la, lo, name))

    done_file = out_dir / ".done_cop120_blocks.json"
    done_b10 = {tuple(x) for x in json.loads(done_file.read_text())} if (done_file.is_file() and dem_tif.is_file()) else set()

    if not dem_tif.is_file():
        prof_dem = dict(
            driver="GTiff", height=H, width=W, count=1, dtype="uint16", crs="EPSG:4326",
            transform=tf, nodata=0, tiled=True, blockxsize=256, blockysize=256,
            compress="zstd", zstd_level=6, predictor=2, BIGTIFF="YES",
        )
        prof_wbm = dict(
            driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs="EPSG:4326",
            transform=tf, nodata=255, tiled=True, blockxsize=256, blockysize=256,
            compress="zstd", zstd_level=6, BIGTIFF="YES",
        )
        with rasterio.open(dem_tif, "w", **prof_dem) as ds:
            ds.scales = (0.25,)
            ds.offsets = (-1000.0,)
        with rasterio.open(wbm_tif, "w", **prof_wbm):
            pass

    def _fetch_4s(item, chm_block: np.ndarray | None, lat10: int, lon10: int):
        la, lo, name = item
        dem_url = BM.COP_COG_URL.format(n=name)
        wbm_url = COP_WBM_URL.format(n=name, w=name.replace("_DEM", "_WBM"))
        for attempt in range(4):
            try:
                with rasterio.Env(**GDAL_ENV):
                    # OVERVIEW_LEVEL=1 is 4" (900x900) for |lat|<60; fallback out_shape handles >=60 cleanly!
                    kw = {"OVERVIEW_LEVEL": 1} if abs(la) < 60 else {}
                    with rasterio.open(dem_url, **kw) as ds:
                        dem = ds.read(1, out_shape=(ppd, ppd), resampling=Resampling.average).astype(np.float32)
                        if ds.nodata is not None and np.isfinite(ds.nodata):
                            dem = np.where(dem == ds.nodata, np.nan, dem)
                    try:
                        with rasterio.open(wbm_url, **kw) as ws:
                            wbm = ws.read(1, out_shape=(ppd, ppd), resampling=Resampling.nearest).astype(np.uint8)
                    except Exception:
                        wbm = np.where(~np.isfinite(dem), 1, 0).astype(np.uint8)
                if chm_block is not None:
                    r0 = (lat10 + 10 - (la + 1)) * ppd
                    c0 = (lo - lon10) * ppd
                    if 0 <= r0 and r0 + ppd <= chm_block.shape[0] and 0 <= c0 and c0 + ppd <= chm_block.shape[1]:
                        dem = _apply_guarded_chm(dem, wbm, chm_block[r0:r0 + ppd, c0:c0 + ppd])
                # Quantize to 0.25 m uint16 (offset=-1000 -> range -999.75..+15383.75 m, 0=nodata!)
                valid = np.isfinite(dem)
                q = np.where(valid, np.clip(np.rint((dem + 1000.0) * 4.0), 1, 65535), 0).astype(np.uint16)
                return la, lo, q, wbm
            except Exception:
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
        return None

    b10_list = sorted(by_b10.keys())
    print(f"build_cop120: {len(cop_tiles)} tiles across {len(b10_list)} 10x10 blocks (done={len(done_b10)})", flush=True)

    with rasterio.open(dem_tif, "r+") as ds_dem, rasterio.open(wbm_tif, "r+") as ds_wbm:
        ds_dem.scales = (0.25,)
        ds_dem.offsets = (-1000.0,)
        for bi, b10 in enumerate(b10_list):
            if b10 in done_b10:
                continue
            items = by_b10[b10]
            chm_paths = chm_cache.ensure_blocks({b10}, workers=1)
            chm_p = chm_paths.get(b10)
            chm_block = BM._load_meta_block(chm_p, b10[0], b10[1], ppd=ppd) if (chm_p is not None and chm_p.is_file()) else None
            with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
                for res in ex.map(lambda it: _fetch_4s(it, chm_block, b10[0], b10[1]), items):
                    if res is None:
                        continue
                    la, lo, q, wbm = res
                    row0 = (lat_max - (la + 1)) * ppd
                    col0 = (lo - lon_min) * ppd
                    win = Window(col0, row0, ppd, ppd)
                    ds_dem.write(q, 1, window=win)
                    ds_wbm.write(wbm, 1, window=win)
            del chm_block
            done_b10.add(b10)
            done_file.write_text(json.dumps([list(x) for x in sorted(done_b10)]))
            chm_cache.release_except(set())
            if (bi + 1) % 5 == 0 or bi + 1 == len(b10_list):
                print(f"  [cop120 block {bi+1:3d}/{len(b10_list)} {b10}] tiles={len(items)} ({time.time()-t0:.0f}s)", flush=True)

    # Build centered exam960_v2_fixture.npz (ZERO block overhangs across all 11 HELD_BLOCKS!)
    print(f"Building {ex9_path} from 4\" bare-earth mosaic (centered windows, zero overhangs)...", flush=True)
    # 22 centered windows (2 per block -> 11 val + 11 test, strictly inside HELD_BLOCKS!)
    ex9_specs = []
    for bname, la0, la1, lo0, lo1, gt60 in G.HELD_BLOCKS:
        la_mid = 0.5 * (la0 + la1)
        lo_mid = 0.5 * (lo0 + lo1)
        dlo = min(0.8, 0.22 * (lo1 - lo0))
        fam_map = {
            "colorado_plateau": "canyon", "alps_dolomites": "glacial", "himalaya_tibet": "glacial",
            "guilin_karst": "karst", "sahara_tassili": "sand_sea", "andes_coast": "canyon",
            "norway_fjords_gt60": "fjords", "alaska_brooks_gt60": "glacial",
            "mississippi_floodplain": "plains", "amazon_rainforest": "plains", "great_plains_steppe": "plains",
        }
        fam = fam_map[bname]
        ex9_specs.append((f"{bname}_w", bname, la_mid, lo_mid - dlo, fam, gt60, bname in ("andes_coast", "norway_fjords_gt60"), "val"))
        ex9_specs.append((f"{bname}_e", bname, la_mid, lo_mid + dlo, fam, gt60, bname in ("andes_coast", "norway_fjords_gt60"), "test"))

    arrays: dict[str, np.ndarray] = {}
    meta_list = []
    with rasterio.open(dem_tif) as cds, rasterio.open(etopo_path) as eds:
        wds = rasterio.open(wbm_tif) if wbm_tif.is_file() else None
        try:
            for name, blk, lat, lon, fam, gt60, coastal, split in ex9_specs:
                # sample_laea_960 reads scaled float via band + WBM ocean mask (code 1)!
                res = _sample_laea_960_scaled(cds, eds, lat, lon, n=G1.PAD_WIN, wbm_ds=wds)
                assert res is not None, f"Failed to sample exam960_v2 window {name} ({lat},{lon})"
                h_pad, sea_pad = res
                c7 = G1.coarse_mean_7680(h_pad)
                c_sz = G1.PAD_WIN // G1.COARSE_FACTOR
                sea_c = sea_pad.reshape(c_sz, G1.COARSE_FACTOR, c_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
                sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
                arrays[f"w_{name}_h"] = h_pad[sl, sl].astype(np.float32)
                arrays[f"w_{name}_sea"] = sea_pad[sl, sl].astype(np.float32)
                arrays[f"w_{name}_c7680"] = c7.astype(np.float32)
                arrays[f"w_{name}_sea_c"] = sea_c.astype(np.float32)
                meta_list.append({"name": name, "block": blk, "lat": lat, "lon": lon, "family": fam, "gt60": gt60, "coastal": coastal, "split": split})

            seam_pad = 384 + 2 * G1.PAD_MARGIN
            sh, ssea = _sample_laea_960_scaled(cds, eds, 46.25, 9.25, n=seam_pad, wbm_ds=wds)
            sc7 = G1.coarse_mean_7680(sh)
            sc_sz = seam_pad // G1.COARSE_FACTOR
            ssea_c = ssea.reshape(sc_sz, G1.COARSE_FACTOR, sc_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
            sl_s = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + 384)
            arrays["seam_h"] = sh[sl_s, sl_s].astype(np.float32)
            arrays["seam_c7680"] = sc7.astype(np.float32)
            arrays["seam_sea_c"] = ssea_c.astype(np.float32)
        finally:
            if wds is not None:
                wds.close()

    buyers = EX9._make_macro_buyer_maps(c_sz=G1.PAD_WIN // G1.COARSE_FACTOR)
    for bname, (bc7, bsea) in buyers.items():
        arrays[f"{bname}_c7680"] = bc7
        arrays[f"{bname}_sea_c"] = bsea
    arrays["meta_json"] = np.array(json.dumps({"windows": meta_list, "buyers": list(buyers.keys())}))
    np.savez_compressed(ex9_path, **arrays)
    print(f"Built {dem_tif} ({dem_tif.stat().st_size/1e9:.2f} GB) & {ex9_path} ({ex9_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.0f}s", flush=True)
    return dem_tif, ex9_path


def _sample_laea_960_scaled(cop_ds, etopo_ds, lat: float, lon: float, n: int = G1.PAD_WIN, wbm_ds=None) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample 960 m LAEA window from 0.25 m scaled uint16 `cop120_global_dm.tif` + `cop120_wbm.tif` + ETOPO."""
    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * G1.DX
    dst_tf = from_origin(-half, half, G1.DX, G1.DX)
    west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", -half, -half, half, half, densify_pts=16)

    # Read bounding window from cop_ds and unscale uint16 -> float32 metres BEFORE Resampling.average!
    col0, row0 = ~cop_ds.transform * (max(-180.0, west - 0.1), min(85.0, north + 0.1))
    col1, row1 = ~cop_ds.transform * (min(180.0, east + 0.1), max(-60.0, south - 0.1))
    c0, c1 = max(0, int(math.floor(min(col0, col1)))), min(cop_ds.width, int(math.ceil(max(col0, col1))))
    r0, r1 = max(0, int(math.floor(min(row0, row1)))), min(cop_ds.height, int(math.ceil(max(row0, row1))))
    win = Window(c0, r0, c1 - c0, r1 - r0)
    raw = cop_ds.read(1, window=win)
    sc = float(cop_ds.scales[0]) if cop_ds.scales else 0.25
    of = float(cop_ds.offsets[0]) if cop_ds.offsets else -1000.0
    src_f = np.where(raw == 0, np.nan, raw.astype(np.float32) * sc + of)
    src_tf = cop_ds.window_transform(win)

    cop = np.full((n, n), np.nan, dtype=np.float32)
    reproject(
        source=src_f, destination=cop,
        src_transform=src_tf, src_crs=cop_ds.crs, src_nodata=np.nan,
        dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    oc = None
    if wbm_ds is not None:
        wraw = wbm_ds.read(1, window=win)
        oc_src = (wraw == 1).astype(np.float32)
        oc = np.full((n, n), np.nan, dtype=np.float32)
        if oc_src.any():
            reproject(
                source=oc_src, destination=oc,
                src_transform=src_tf, src_crs=wbm_ds.crs, src_nodata=np.nan,
                dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                resampling=Resampling.average,
            )
    etopo = np.full((n, n), np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(etopo_ds, 1), destination=etopo,
        src_transform=etopo_ds.transform, src_crs=etopo_ds.crs, src_nodata=etopo_ds.nodata,
        dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    et64 = np.where(np.isfinite(etopo), etopo, 0.0).astype(np.float64)
    cop_v = np.isfinite(cop)
    if float(((~cop_v) & (et64 > 5.0)).mean()) > 0.01:
        return None
    if oc is not None:
        oc_clean = np.where(np.isfinite(oc), oc, np.where(cop_v, 0.0, np.nan))
        sea_f = np.where(np.isfinite(oc_clean), oc_clean, np.where(et64 <= 5.0, 1.0, 0.0))
        sea = sea_f >= 0.5
    else:
        sea = (~cop_v) & (et64 <= 5.0)
    cop_clean = np.where(cop_v, cop, et64)
    if sea.any():
        dist = ndimage.distance_transform_edt(sea)
        w = np.clip((dist - 1.0) / 3.0, 0.0, 1.0)
        sw = w * w * (3.0 - 2.0 * w)
        h_out = np.where(sea, np.minimum(et64, 0.0) * sw, cop_clean)
    else:
        h_out = cop_clean
    h_out = np.where((~cop_v) & (~sea), et64, h_out)
    return h_out.astype(np.float32), sea.astype(np.float32)


# ---- Local Mac Selftest ----

def selftest():
    """Live AWS selftest on 1 paired tile (Grand Canyon + Lake Geneva) verifying WBM split, CHM guard, 3DEP PSD, and shard loader."""
    t0 = time.time()
    etopo_p = G.ETOPO60_DEFAULT
    assert etopo_p.is_file(), f"Missing local ETOPO: {etopo_p}"

    # 1. Verify Lake Geneva WBM binary split & (wbm==0) CHM guard!
    geneva_name = _cop_tile_name(46, 6)
    td_gen = fetch_cop_tile_bare_earth(geneva_name, 46, 6, res_mode="2s", chm_path=None)
    assert td_gen is not None and td_gen["dem"].shape == (1800, 1800)
    assert (td_gen["wbm"] == 2).sum() > 100_000, "Lake Geneva WBM code 2 missing!"
    # Synthetic 30 m forest canopy everywhere: lake pixels MUST be 100% untouched!
    fake_chm = np.full_like(td_gen["dem"], 30.0)
    dem_after = _apply_guarded_chm(td_gen["dem"], td_gen["wbm"], fake_chm)
    lake_mask_1s = (td_gen["wbm"] == 2)
    lake_diff = float(np.nanmax(np.abs(dem_after[lake_mask_1s] - td_gen["dem"][lake_mask_1s])))
    assert lake_diff == 0.0, f"CHM guard leaked into lake pixels: max_diff={lake_diff}"

    # 2. Verify paired Grand Canyon 2" Cop vs 3DEP ~20 m float32 + shard round-trip in G2ShardDataset!
    with rasterio.open(etopo_p) as eds:
        gc_tiles = {}
        gc_lid = {}
        for k in _needed_deg_tiles(36.15, -112.15, n=G.PAD_WIN, dx=G.DX):
            gc_tiles[k] = fetch_cop_tile_bare_earth(_cop_tile_name(k[0], k[1]), k[0], k[1], res_mode="2s")
            gc_lid[k] = fetch_usgs_3dep_tile(k[0], k[1])
        h_cop, sea, lake = warp_tiles_to_laea_240(gc_tiles, eds, 36.15, -112.15, n=G.PAD_WIN)
        h_lid = warp_lidar_to_laea_240(gc_lid, 36.15, -112.15, n=G.PAD_WIN)
    assert h_cop is not None and h_lid is not None
    r_psd = EX2._radial_psd_and_fft_corr(h_cop[32:288, 32:288], h_lid[32:288, 32:288])["psd_048_070_ratio"]
    assert 0.90 <= r_psd <= 1.08, f"Unexpected 2\" Cop vs 3DEP PSD on Grand Canyon: {r_psd}"

    # 3. Verify shard write + G2ShardDataset paired pool & lake_u8 loading!
    tmp_dir = Path(tempfile.mkdtemp(prefix="pack_sharp_selftest_"))
    try:
        items = [
            _pack_one_window_dict(h_lid, sea, lake, 40.0, -75.0, "canyon", "paired_lidar", source_is_lidar=1.0, is_paired=True),
            _pack_one_window_dict(h_cop, sea, lake, 40.0, -75.0, "canyon", "paired_cop", source_is_lidar=0.0, is_paired=True),
        ]
        _write_shard(tmp_dir / "shard_0000", items)
        ds = PD.G2ShardDataset(tmp_dir)
        assert ds.n == 2 and ds.is_paired.all() and ds.source_is_lidar.tolist() == [1.0, 0.0]
        raw = ds.make_cpu_raw(np.array([0, 1]), np.random.default_rng(0), clean_only=True)
        assert raw["lake_pad"].shape == (2, G.PAD_WIN, G.PAD_WIN) and raw["has_lake"].tolist() == [1.0, 1.0]
        assert raw["source_is_lidar"].tolist() == [1.0, 0.0]
    finally:
        shutil.rmtree(tmp_dir)

    # 4. Verify all 160 exam240_v2 specs lie inside HELD_BLOCKS & split 80/80 val/test!
    tot_specs = sum(len(s[-1]) for s in _EX2_BLOCK_SPECS)
    assert tot_specs == 160, f"Expected 160 exam240_v2 specs, got {tot_specs}"
    for bname, _, _, _, _, _, seeds in _EX2_BLOCK_SPECS:
        for wn, la, lo, fam, _ in seeds:
            assert G.excluded_from_training(la, lo, buffer_km=0.0), f"{wn} outside HELD_BLOCKS"
            assert fam in G.FAMILIES, f"Unknown family {fam} on {wn}"

    print(f"pack_sharp selftest OK in {time.time()-t0:.1f}s | LakeGeneva lake_chm_diff=0.0m | "
          f"GrandCanyon 2\"Cop_vs_3DEP psd_048_070={r_psd:.4f} | 160 exam240_v2 specs verified!", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-exams", action="store_true")
    ap.add_argument("--pack-g2-global", action="store_true")
    ap.add_argument("--pack-g2-paired-lidar", action="store_true")
    ap.add_argument("--pack-g2-canyon-lidar", action="store_true")
    ap.add_argument("--build-cop120", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build/v2_data"))
    ap.add_argument("--etopo", default=str(G.ETOPO60_DEFAULT))
    ap.add_argument("--cache-dir", default="/tmp/pack_sharp_cache")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--n-pairs", type=int, default=1600)
    ap.add_argument("--shard-size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=202602)
    ap.add_argument("--block-start", type=int, default=0)
    ap.add_argument("--block-end", type=int, default=0)
    ap.add_argument("--shard-prefix", default="shard_")
    ap.add_argument("--skip-ocean", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    out_dir = Path(a.out_dir)
    etopo_p = Path(a.etopo)
    cache_dir = Path(a.cache_dir)
    if a.build_exams:
        build_exam240_v2(out_dir / "exam240_v2_fixture.npz", etopo_p, cache_dir, workers=a.workers)
    if a.pack_g2_global:
        pack_g2_global(out_dir / "g2_pack_v2", n_target=a.n, etopo_path=etopo_p, cache_dir=cache_dir,
                       shard_size=a.shard_size, workers=a.workers, seed=a.seed,
                       block_start=a.block_start, block_end=a.block_end,
                       shard_prefix=a.shard_prefix, skip_ocean=a.skip_ocean)
    if a.pack_g2_paired_lidar:
        pack_g2_paired_lidar(out_dir / "g2_pack_v2", n_pairs=a.n_pairs, etopo_path=etopo_p, cache_dir=cache_dir,
                             shard_size=a.shard_size, workers=a.workers, seed=a.seed + 100)
    if a.pack_g2_canyon_lidar:
        pack_g2_canyon_lidar(out_dir / "g2_pack_v2", n_pairs=a.n_pairs, etopo_path=etopo_p, cache_dir=cache_dir,
                             shard_size=a.shard_size, workers=a.workers, seed=a.seed + 200)
    if a.build_cop120:
        build_cop120_and_exam960_v2(out_dir, etopo_p, cache_dir, workers=a.workers)


if __name__ == "__main__":
    main()
