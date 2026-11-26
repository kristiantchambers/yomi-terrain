# Data and model credits (`yomi-terrain`)

Started from Pilgrim's `docs/project/credits.md` (AT85, 17 Oct 2026), scoped to the learnt terrain stack. Every source
used in training or baked into shipped weights is recorded here with its licence and attribution notice.

**Clean-to-sell rule (`AGENTS.md`):** Train only on data whose licence allows commercial use. No copied non-commercial
code (EDM2, DMD2, IMM); no Terrain Diffusion code or weights; no MERIT DEM, WorldClim, or Japan GSI in Stage G.

## Stage G (`G1` 960 m & `G2` 240 m) — commercial-clean sources

| Name | Provider | Licence | Used for | Ships | Notice |
|---|---|---|---|---|---|
| Copernicus DEM GLO-30 (WorldDEM-30) | ESA and Airbus Defence and Space (TanDEM-X data © DLR), under the EU's Copernicus programme; AWS `copernicus-dem-30m` | Copernicus WorldDEM-30 licence: free; reproduction, distribution, modification and combination allowed, commercial use included | G2 240 m (`cop240_global.tif`), G1 960 m (`cop960_global_v2.tif`, 4× area-averaged from `cop240_global.tif`), and `exam240` / `exam960` ground via Pilgrim's bare-earth mosaic (`lv30_mosaic.py` from bare-earth GLO-30 tiles) | Ships (derived) | **Mandatory**: N1 |
| High Resolution Canopy Height Maps (CHM), global 0.00025° average | Meta and World Resources Institute (WRI), 2024; source imagery © 2016 Maxar | CC BY 4.0 (AWS Open Data registry) | Bare-earth adjustment subtracted from Copernicus GLO-30 before `cop240_global.tif` / `cop960_global_v2.tif` downsampling (`meta-canopy-curve-v1`) | Ships (derived) | **Mandatory** (CC BY 4.0): N2 (Meta/WRI line) |
| ETOPO 2022 (60 arc-second surface global relief model) | NOAA NCEI | CC0 1.0 ("not subject to copyright protection in the United States"); NCEI asks for its citation | Ocean bathymetry and coastline join (`etopo_60s_surface.tif`) in G1/G2 training and `exam960`/`exam240` | Ships (derived) | N3 (requested, not mandatory) |
| USGS 3DEP 1/3 arc-second (~10 m) DEM | U.S. Geological Survey, National Geospatial Program | Public domain; credit requested | Downsampled to 240 m LAEA as held-out bare-earth reference windows in `exam240` only | Offline (`exam240` reference) | N3 (requested) |

> **External evaluation reference only:** Terrain Diffusion's release / `fork240-models` and `skeleton-head-d8` in
> Pilgrim (`build/tdrt/`) are read from Pilgrim's built artifacts solely as a held-out benchmark reference inside
> `exam240` (`stage_g/fork240_ref.py`). Neither Terrain Diffusion code/weights nor WorldClim data enter Stage G's model,
> training data, or shipping weights.

## Inherited finer levels (`lv30-v2-karst`, `lv75-v2-karst`, `lv-walk-v2`)

Carried over from Pilgrim (`docs/project/credits.md`). These three trained levels currently remain in Pilgrim pending
Stage G adoption and commercial-clearance review of flags **F1**, **F11**, and **F12** below. Stage G uses none of those
flagged sources.

| Name | Provider | Licence | Used for | Ships | Notice |
|---|---|---|---|---|---|
| Copernicus DEM GLO-30 (WorldDEM-30) | ESA / Airbus / DLR | Copernicus WorldDEM-30 licence (commercial use allowed) | `lv30-v2` 30 m conditioning and targets; karst fine-tune Asian windows (F12) | Ships (file and derived) | **Mandatory**: N1 |
| USGS 3DEP 1 m lidar DEM | U.S. Geological Survey, National Geospatial Program | Public domain; credit requested | `lv-walk-v2` US sites, ~84% of `lv75-v2` windows, karst Puerto Rico replay | Ships (derived) | N3 (requested) |
| swissALTI3D | Federal Office of Topography swisstopo | swisstopo free geodata terms (commercial use allowed; mandatory source reference) | `lv-walk-v2` 10 Alpine & Jura sites | Ships (derived) | **Mandatory**: N4 |
| National lidar terrain models abroad (France & Réunion, Canada, Norway, New Zealand, Canary Islands, Slovenia, Spain, Navarra, Bolzano, Bavaria, Czechia) | IGN France (LiDAR HD); NRCan (HRDEM); Kartverket (NHM DTM); LINZ; IGN/CNIG (MDT05); Gobierno de Navarra; GURS/ARSO; Province of Bolzano; Bayerische Vermessungsverwaltung; ČÚZK | Etalab Open Licence 2.0 (IGN France); Open Government Licence – Canada (NRCan); CC0 1.0 (Bolzano); CC BY 4.0 (the rest) | ~16% of `lv75-v2` windows, `lv30-v2` lidar packs, `lv-walk-v2` | Ships (derived) | **Mandatory**: N12 |
| GSI DEM5A (5 m lidar DTM) & 2 m Japan lidar | Geospatial Information Authority of Japan (GSI) | Government of Japan Standard Terms of Use 2.0; Survey Act procedure may apply **(uncertain)** | 77 tiles (~0.3%) in `lv75-v2`, `lv30-v2`, and karst replay; Japan 2 m shard in `lv-walk-v2` | Ships (derived) | N12; **flag F11** |
| ESA WorldCover 2021 v200 | ESA; WorldCover consortium (VITO et al.) | CC BY 4.0 (mandatory acknowledgement & citation) | Farmland masks in `lv-walk-v2` training | Ships (derived) | **Mandatory**: N2 |
| OpenStreetMap | OpenStreetMap contributors (OSMF) | ODbL 1.0 | Built-ground loss weights in `lv-walk-v2` training (private training weights only) | Ships (derived, masks only) | **Mandatory**: N6 (docs/credits) |
| WorldClim 2.1 (bioclimatic, 10' and 30") | Fick and Hijmans, `worldclim.org` | **Non-commercial** without prior permission | Climate conditioning planes in `lv30-v2`, `lv75-v2`, `lv-walk-v2` | Ships (derived) | N5; **flag F1** |

## Commercial-readiness flags (inherited finer levels only)

- **F1, WorldClim 2.1 is non-commercial.** `worldclim.org` bars commercial use without prior permission. All three
  inherited `LevelUNet-v2` levels received WorldClim planes during training (`with_climate`). Measuring them with vs
  without climate (`23 Nov` in Pilgrim) shifts ground by 4–14% of a seed change and roughness by <1%. Commercial shipping
  requires either WorldClim's written permission (`info@worldclim.org`) or retraining those finer levels without WorldClim
  (as Stage G already does).
- **F11, Japan GSI tiles.** 77 GSI DEM5A tiles (~0.3% of `lv75-v2`) and the Japan 2 m shard in `lv-walk-v2` carry a
  potential Japanese Survey Act approval requirement. Ask GSI or retrain those levels without Japan tiles before commercial
  release.
- **F12, karst fine-tune scripts outside git.** `lv30-v2-karst` and `lv75-v2-karst` were fine-tuned by scripts kept
  outside git in Pilgrim (`build/karst-packs/`). Retain provenance before commercial release or fold cleanly into our own
  open training pipeline.

> Stage G (`G1` & `G2`) avoids **F1**, **F11**, and **F12** completely by training strictly on bare-earth Copernicus GLO-30 + Meta
> CHM curve + NOAA ETOPO 2022 60s with zero climate inputs and zero Japan GSI or MERIT data.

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

### N4. swisstopo (mandatory source reference, inherited `lv-walk-v2`)

```
©swisstopo
```

### N5. WorldClim (inherited finer levels only; flag F1)

```
Fick, S.E. and R.J. Hijmans, 2017. WorldClim 2: new 1km spatial resolution climate surfaces for global land areas. International Journal of Climatology 37 (12): 4302-4315.
```

### N6. OpenStreetMap (ODbL, inherited `lv-walk-v2` loss masks)

```
© OpenStreetMap contributors. Available under the Open Database License: https://www.openstreetmap.org/copyright
```

### N12. National lidar terrain models abroad & GSI (inherited finer levels only)

Credits required by each provider before commercial distribution: IGN France (LiDAR HD, Etalab Open Licence 2.0),
Natural Resources Canada (HRDEM, Open Government Licence – Canada), Kartverket (NHM DTM), LINZ (Toitū Te Whenua Land
Information New Zealand), IGN/CNIG (MDT05), Gobierno de Navarra, GURS/ARSO, Bayerische Vermessungsverwaltung, ČÚZK,
and GSI (subject to F11 clearance). Province of Bolzano is CC0 1.0.
