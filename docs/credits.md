# Data and model credits (`yomi-terrain`)

Started from Pilgrim's `docs/project/credits.md` (AT85, 17 Oct 2026), scoped to the learnt terrain stack. Every source
used in training or baked into shipped weights is recorded here with its licence and attribution notice.

**Clean-to-sell rule (`AGENTS.md`):** Train only on data whose licence allows commercial use. No copied non-commercial
code (EDM2, DMD2, IMM); no Terrain Diffusion code or weights; **zero MERIT DEM, zero WorldClim, zero Japan GSI, zero ArcticDEM/REMA stereo, and zero Alaska IFSAR** across **all 5 stages** of our clean `yomi-terrain` stack.

## Stage G (`G1` 960 m & `G2` 240 m) — commercial-clean sources

| Name | Provider | Licence | Used for | Ships | Notice |
|---|---|---|---|---|---|
| Copernicus DEM GLO-30 (WorldDEM-30) + Water Body Mask (WBM) | ESA and Airbus Defence and Space (TanDEM-X data © DLR), under the EU's Copernicus programme; AWS `copernicus-dem-30m` | Copernicus WorldDEM-30 licence: free; reproduction, distribution, modification and combination allowed, commercial use included | G2 240 m (`cop240_global.tif`), G1 960 m (`cop960_global_v2.tif`, `cop120_global_dm.tif`, `cop120_wbm.tif` lake/coast masks), and `exam240` / `exam960` ground via bare-earth mosaic (`lv30_mosaic.py`) | Ships (derived) | **Mandatory**: N1 |
| High Resolution Canopy Height Maps (CHM), global 0.00025° average | Meta and World Resources Institute (WRI), 2024; source imagery © 2016 Maxar | CC BY 4.0 (AWS Open Data registry) | Bare-earth adjustment subtracted from Copernicus GLO-30 before `cop240_global.tif` / `cop960_global_v2.tif` / `cop120_global_dm.tif` downsampling (`meta-canopy-curve-v1`) | Ships (derived) | **Mandatory** (CC BY 4.0): N2 (Meta/WRI line) |
| ETOPO 2022 (60 arc-second surface global relief model) | NOAA NCEI | CC0 1.0 ("not subject to copyright protection in the United States"); NCEI asks for its citation | Ocean bathymetry and coastline join (`etopo_60s_surface.tif`) in G1/G2 training and `exam960`/`exam240` | Ships (derived) | N3 (requested, not mandatory) |
| USGS 3DEP 1/3 arc-second (~10 m) & 1 m bare-earth LiDAR DEM | U.S. Geological Survey, National Geospatial Program | Public domain; credit requested | Downsampled to 240 m LAEA as bare-earth training & held-out reference windows in G2 (`pack_data.py`, `exam240`) | Ships (derived) | N3 (requested) |
| National bare-earth LiDAR DTMs (Europe, Canada, New Zealand) | IGN France, NRCan, Kartverket, LINZ, IGN/CNIG, Gobierno de Navarra, GURS/ARSO, Province of Bolzano, Bayerische Vermessungsverwaltung, ČÚZK, swisstopo | Commercial-allowed open government / CC BY 4.0 / CC0 / Etalab 2.0 / OGL-Canada / swisstopo terms | Downsampled bare-earth 240 m G2 training windows (paired with Copernicus GLO-30) | Ships (derived) | **Mandatory**: N4, N12 |

> **External evaluation reference only:** Terrain Diffusion's release / `fork240-models` and `skeleton-head-d8` in
> Pilgrim (`build/tdrt/`) are read from Pilgrim's built artifacts solely as a held-out benchmark reference inside
> `exam240` (`stage_g/fork240_ref.py`). Neither Terrain Diffusion code/weights nor WorldClim data enter any model,
> training data, or shipping weights.

## Stage F (30 m, 7.5 m, and Walkable 2 m / 1 m / 0.5 m) — commercial-clean rebuilds

All Stage F models (`lv30_v4_tight`, `lv75_v4_tight`, `lv_walk_v5_clean`) are trained **clean from Step 0** using `stage_f/hygiene.py`, permanently eliminating **F1 (WorldClim 2.1)**, **F11 (Japan GSI)**, **F12 (untracked scripts)**, **ArcticDEM/REMA stereo**, and **Alaska IFSAR** (`lat > 50, -170 <= lon <= -129`):

| Name | Provider | Licence | Used for | Ships | Notice |
|---|---|---|---|---|---|
| Copernicus DEM GLO-30 (WorldDEM-30) | ESA / Airbus / DLR | Copernicus WorldDEM-30 licence (commercial use allowed) | 30 m conditioning & bare-earth-adjusted targets (`lv30_v4_tight`), coarse context in 7.5 m | Ships (derived) | **Mandatory**: N1 |
| USGS 3DEP 1 m & 1/3 arc-second (~10 m) bare-earth LiDAR DEM (CONUS + Puerto Rico + Hawaii; zero Alaska IFSAR) | U.S. Geological Survey, National Geospatial Program | Public domain; credit requested | US sites in 30 m (`stage_f/pack_3dep_lv30.py`: Moab/Colorado Plateau sandstone pillars & mesas, Puerto Rico & Kentucky karst, Great Plains/SW badlands, Hawaii ridges), 7.5 m (`~84%` of windows), and Walkable 2 m / 1 m / 0.5 m | Ships (derived) | N3 (requested) |
| swissALTI3D | Federal Office of Topography swisstopo | swisstopo free geodata terms (commercial use allowed; mandatory source reference) | Alpine & Jura sites in 7.5 m and Walkable Detail | Ships (derived) | **Mandatory**: N4 |
| National bare-earth LiDAR DTMs (France & Réunion, Canada, Norway, New Zealand, Canary Islands, Slovenia, Spain, Navarra, Bolzano, Bavaria, Czechia) | IGN France (LiDAR HD); NRCan (HRDEM); Kartverket (NHM DTM); LINZ; IGN/CNIG (MDT05); Gobierno de Navarra; GURS/ARSO; Province of Bolzano; Bayerische Vermessungsverwaltung; ČÚZK | Etalab Open Licence 2.0 (IGN France); Open Government Licence – Canada (NRCan); CC0 1.0 (Bolzano); CC BY 4.0 (the rest) | Non-US bare-earth windows across 30 m, 7.5 m, and Walkable Detail | Ships (derived) | **Mandatory**: N12 |
| ESA WorldCover 2021 v200 | ESA; WorldCover consortium (VITO et al.) | CC BY 4.0 (mandatory acknowledgement & citation) | Farmland masks in Walkable Detail training | Ships (derived) | **Mandatory**: N2 |
| OpenStreetMap | OpenStreetMap contributors (OSMF) | ODbL 1.0 | Built-ground loss masks in Walkable Detail training (private training weights only) | Ships (derived, masks only) | **Mandatory**: N6 (docs/credits) |

## Commercial-readiness audit status (ALL FLAGS RESOLVED)

- **F1 (WorldClim 2.1) — ELIMINATED:** Climate channels `cv[2:6]` are strictly zeroed (`with_climate: 0`) across all 5 stages from Step 0.
- **F11 (Japan GSI DEM5A / 2 m) — ELIMINATED:** Blocked by `stage_f/hygiene.py` (`BANNED_RE`) at both pack and shard-load time; verified `0` Japan windows in live training shards.
- **F12 (Untracked karst scripts) — ELIMINATED:** All karst & scarce-landform pools are loaded directly inside version-controlled `stage_f/` and `stage_g/` trainers.
- **Satellite Stereo (ArcticDEM / REMA) & Alaska IFSAR — ELIMINATED:** Blocked by `stage_f/hygiene.py` (`BANNED_RE` + `lat > 50, -170 <= lon <= -129` + fail-closed Alaska name guard); verified `0` Alaska/stereo windows in live training shards.

## Notices, ready to paste

### N1. Copernicus DEM (mandatory: Article 6(b) and 6(c) of WorldDEM-30 licence)

```
produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved
The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30
```

### N2. Attribution-licensed data (CC BY 4.0)

```
Meta and World Resources Institute (WRI) - 2024. High Resolution Canopy Height Maps (CHM). Source imagery for CHM (c) 2016 Maxar. (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium
Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M., Herold, M., Tsendbazar, N.E., Xu, P., Ramoino, F., Arino, O., 2022. ESA WorldCover 10 m 2021 v200. https://doi.org/10.5281/zenodo.7254221 (CC BY 4.0)
```

### N3. Public-domain and CC0 data (citations requested)

```
NOAA National Centers for Environmental Information. 2022: ETOPO 2022 60 Arc-Second Global Relief Model. NOAA National Centers for Environmental Information. https://doi.org/10.25921/fd45-gt74
Map services and data available from U.S. Geological Survey, National Geospatial Program.
```

### N4. swisstopo (mandatory source reference, Walkable Detail & 7.5 m)

```
©swisstopo
```

### N6. OpenStreetMap (ODbL, Walkable Detail private training loss masks only)

```
© OpenStreetMap contributors. Available under the Open Database License: https://www.openstreetmap.org/copyright
```

### N12. National bare-earth lidar terrain models abroad (commercial-allowed open licences)

Credits required by each provider before commercial distribution: IGN France (LiDAR HD, Etalab Open Licence 2.0),
Natural Resources Canada (HRDEM, Open Government Licence – Canada), Kartverket (NHM DTM, CC BY 4.0), LINZ (Toitū Te
Whenua Land Information New Zealand, CC BY 4.0), IGN/CNIG (MDT05, CC BY 4.0), Gobierno de Navarra (CC BY 4.0),
GURS/ARSO (CC BY 4.0), Bayerische Vermessungsverwaltung (CC BY 4.0), ČÚZK (CC BY 4.0). Province of Bolzano is CC0 1.0.
*(Japan GSI DEM5A and WorldClim 2.1 are permanently excluded from all `yomi-terrain` stages.)*
