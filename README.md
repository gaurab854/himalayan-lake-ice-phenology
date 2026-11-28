# Himalayan Lake Ice Phenology

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model: U-Net CNN](https://img.shields.io/badge/Model-U--Net%20(Encoder--Decoder%20CNN)-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Validation: Spatial LOBO-CV](https://img.shields.io/badge/Validation-Leave--One--Basin--Out%20CV-2ea44f)](#spatial-leave-one-basin-out-cross-validation-lobo-cv)
[![Data: GEE & ERA5-Land](https://img.shields.io/badge/Data-Sentinel--2%20%7C%20ERA5--Land-4285F4?logo=googleearth&logoColor=white)](docs/DATASETS.md)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-261230?logo=ruff&logoColor=D7FF64)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

**Physics-guided Sentinel-2 U-Net segmentation and spatio-temporal cryosphere modeling to forecast Himalayan lake ice-off shifts, multi-epoch glacial lake expansion (`2016–2022`), and pre-monsoon meltwater runoff across unseen Himalayan river basins (`2002–2024`).**

---

## Overview & Core Idea

High-altitude glacial and alpine lakes across the **Central Himalaya (`26.5°N–31.5°N, 80.0°E–89.0°E`; `2,990 m–5,484 m`)** are warming faster than the global average—driving earlier spring ice break-up (`BUE_doy`), decreased surface albedo, accelerated moraine-dammed lake expansion, and heightened **Glacial Lake Outburst Flood (GLOF)** and pre-monsoon hydrological shifts.

Most satellite cryosphere studies evaluate models using random pixel or random image splits, which leak valley-specific moraine reflectance, terrain shadow geometry, and lake turbidity into the test set. **This project enforces strict Spatial Leave-One-Basin-Out Cross-Validation (LOBO-CV)** using an **Encoder–Decoder U-Net CNN**:

- **Architecture:** Multi-band **U-Net (Encoder–Decoder CNN)** with multi-scale skip connections (`ResNet-34` / modular U-Net blocks + combined `Dice + Focal` loss) segmenting `0 = Land/Moraine`, `1 = Open Water`, and `2 = Lake Ice/Snow` from Sentinel-2 L2A optical bands (`B2, B3, B4, B8, B11`) and physical elevation/thermal context.
- **Spatial Generalization:** Trained on seen river basins (e.g., `Koshi + Karnali + Transboundary-HMA`) and tested on a **completely held-out river basin** (e.g., `Gandaki`), rotating across all basins to prove generalization to **unseen Himalayan valleys and elevation bands**.
- **Cryosphere & Hydrological Coupling:** Connects U-Net `open_water_fraction` and lake ice cover (`Final_LIC`) with strictly leak-free physical ERA5-Land degree-day (`TDD`, `FDD`), ice-albedo (`solar_radiation * (1 - Final_LIC_lag1)`), and seasonal anomaly features (`MAM` temperature & `DJF` snowfall vs. `2002–2010` baselines).

---

## System Architecture

```mermaid
flowchart LR
    subgraph S1["1. Open Data & GEE Ingestion"]
        A["LI-CCR & Figshare MODIS\n(2002-2024 Phenology)"]
        B["HMA 2016/2022 & Nepal 2023\nGlacial Lake Inventories"]
        C["ERA5-Land Daily Reanalysis\n(5 km Centroid Buffers)"]
        D["Sentinel-2 L2A Patches\n(B2, B3, B4, B8, B11)"]
    end

    subgraph S2["2. Spatial Alignment & Features"]
        E["Central Himalaya Filter\n200 Lakes (102 Glacial, 98 Alpine)\nExpansion Rate (2016 -> 2022)"]
        F["Leak-Free Cryosphere Panels\nPre-Breakup TDD/FDD, Albedo,\nMAM Temp & DJF Snow Anomalies"]
        G["3-Class Weak Supervision\n0: Land | 1: Water | 2: Ice"]
    end

    subgraph S3["3. U-Net + Spatial LOBO-CV"]
        H["U-Net Encoder-Decoder CNN\n(Multi-Scale Skip Connections)"]
        I["Leave-One-Basin-Out Rotation\nKoshi <-> Gandaki <-> Karnali\n<-> Transboundary-HMA"]
    end

    subgraph S4["4. Forecasting & Decision Support"]
        J["Held-Out Valley & Elevation\nmIoU, Dice & OWF MAE"]
        K["Ice-Off Shift (BUE_doy) &\nPre-Monsoon Runoff Simulator\n(CLI + 3-Tab Streamlit App)"]
    end

    A & B --> E
    E & C --> F
    E & D --> G
    G --> H --> I --> J
    F & J --> K
```

---

## Study Domain & Dataset Scale (`2002–2024`)

> **GitHub Data Policy:** Raw CSV/GeoPackage files, `.parquet` panels, `.npy`/`.tif` satellite patches, and trained `.pt`/`.pkl` weights are **strictly excluded via [`.gitignore`](.gitignore)**—only reproducible source code, configurations, and unit tests are tracked in Git.

| Dataset Artifact (Local / Kaggle) | Scope & Contents | Scale | Temporal Span |
| :--- | :--- | ---: | :--- |
| `data/processed/himalayan_lakes_meta.parquet` | `102` strictly glacial lakes + `98` alpine lakes (`Koshi: 46`, `Gandaki: 35`, `Karnali: 30`, `Transboundary-HMA: 89`) with `2016->2022` expansion rates | `200` lakes | `2016`, `2022`, `2023` |
| `data/processed/era5_daily.parquet` | 8 daily ERA5-Land variables (`temp_2m`, `min/max`, `precip`, `snowfall`, `solar`, `snowmelt`, `runoff`) | `1,680,200` rows | `2002–2024` (23 yrs) |
| `data/processed/daily_panel.parquet` | Sub-monthly lake ice cover (`Final_LIC`) + lagged 7d/30d rolling & degree-day features | `188,600` rows | `2002–2024` (23 yrs) |
| `data/processed/annual_panel.parquet` | Leak-free pre-breakup predictors + targets `BUE_doy` & `premonsoon_runoff_anomaly` | `4,600` lake-yrs | Train `02–18` \| Val `19–20` \| Test `21–24` |

Full licensing audit (`CC BY 4.0` & Copernicus Open Licence) and academic citations are documented in **[`docs/DATASETS.md`](docs/DATASETS.md)**.

---

## Spatial Leave-One-Basin-Out Cross-Validation (LOBO-CV)

Every lake and Sentinel-2 patch is grouped strictly by river basin so **zero observations from the test valley ever enter training or validation**:

| Fold | Training Basins (Seen Valleys) | Held-Out Test Basin (Unseen Valley) | Elevation Regime | mIoU *(Pending Kaggle Run)* | Ice Dice/F1 | OWF MAE |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Fold 1** | `Koshi` + `Karnali` + `Transboundary-HMA` | **`Gandaki`** (`35` lakes, e.g., *Thulagi, Tilicho*) | `4,050–4,920 m` | *TBD* | *TBD* | *TBD* |
| **Fold 2** | `Gandaki` + `Karnali` + `Transboundary-HMA` | **`Koshi`** (`46` lakes, e.g., *Tsho Rolpa, Imja, Lower Barun*) | `4,550–5,050 m` | *TBD* | *TBD* | *TBD* |
| **Fold 3** | `Koshi` + `Gandaki` + `Transboundary-HMA` | **`Karnali`** (`30` lakes, e.g., *Rara, Phoksundo*) | `2,990–4,800 m` | *TBD* | *TBD* | *TBD* |
| **Fold 4** | `Koshi` + `Gandaki` + `Karnali` | **`Transboundary-HMA`** (`89` lakes, e.g., *Paiku Tso, Galong Co*) | `4,590–5,484 m` | *TBD* | *TBD* | *TBD* |
| **Mean ± SD** | **All 4 Spatial Folds** | **Unseen Himalayan Basins** | **`2,990–5,484 m`** | *TBD* | *TBD* | *TBD* |

---

## Repository Structure

```text
himalayan-lake-ice-phenology/
├── configs/
│   └── config.yaml                  # Single source of truth (spatial bbox, splits, U-Net & ML hyperparams)
├── docs/
│   └── DATASETS.md                  # Open-data copyright audit & academic citations
├── src/
│   ├── pipeline.py                  # Ordered Stage 1 -> 5 CLI pipeline orchestrator
│   ├── utils/
│   │   ├── config.py                # YAML loader & schema validation
│   │   └── logger.py                # Structured console/JSON logging helper
│   ├── data/
│   │   ├── catalog.py               # Dataset registry & open-license guard
│   │   ├── ingestion.py             # Bounding-box & river-basin spatial filters
│   │   ├── download_and_curate.py   # Stage 1: Open dataset curation (200 lakes, 188.6k rows)
│   │   ├── filter_lakes.py          # Stage 2: Basin tagging & 2016->2022 expansion rates
│   │   └── extract_era5_gee.py      # Stage 3: GEE ERA5-Land batch extractor (yearly chunks + resume)
│   ├── segmentation/
│   │   └── sentinel_water_ice.py    # Stage 4: Sentinel-2 5-band patches, NDWI/NDSI masks & U-Net wrapper
│   ├── features/
│   │   └── build_features.py        # Stage 5: Leak-free TDD/FDD, lagged rolling & anomaly panels
│   ├── models/                      # Stage 6 (Next): U-Net LOBO-CV trainer & phenology models
│   └── inference/                   # Stage 7 (Planned): Warming & snowfall scenario CLI
├── app/                             # Interactive 3-tab Streamlit dashboard (Planned)
├── notebooks/                       # Self-contained Kaggle GPU training notebooks (Planned)
├── tests/                           # 30 unit & anti-leakage tests (pytest)
├── pyproject.toml                   # Python 3.11+, pytest & ruff configuration
└── requirements.txt                 # Project dependencies
```

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/gaurab854/himalayan-lake-ice-phenology.git
cd himalayan-lake-ice-phenology
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Smoke-Test Pipeline & Unit Tests (No External Data Needed)
Generates a lightweight 5-lake fixture (*Tsho Rolpa, Imja Tsho, Thulagi, Rara, Paiku Tso*), verifies spatial filtering, expansion math, Sentinel-2 weak-supervision masks, and strict temporal anti-leakage checks:

```bash
python -m src.pipeline --stage all --smoke-test
python -m pytest -v
```

### 3. Run Full Pipeline Stages Individually
```bash
# Stage 2: Filter raw LI-CCR & multi-epoch inventories to Central Himalaya
python -m src.data.filter_lakes

# Stage 3: Extract daily ERA5-Land reanalysis (2002-2024, yearly chunks with resume)
python -m src.data.extract_era5_gee

# Stage 4: Export Sentinel-2 patches & generate U-Net water/ice overlays
python -m src.segmentation.sentinel_water_ice

# Stage 5: Build leak-free daily_panel.parquet & annual_panel.parquet
python -m src.features.build_features
```

---

## Roadmap Progress

- [x] **Phase 1:** Modular Python 3.11+ scaffold, `config.yaml`, structured logger, and open-data license audit (`CC BY 4.0`).
- [x] **Phase 2:** Central Himalaya spatial filtering (`200` lakes across 4 basins), `2016–2022` expansion rates, and `2002–2024` ERA5-Land daily extraction (`1.68M` rows).
- [x] **Phase 3:** Baseline Sentinel-2 5-band water/ice segmentation module and leak-free cryosphere feature panels (`30/30` tests passing).
- [ ] **Phase 4 (Next — Step 1 & 2):** Multi-basin Sentinel-2 seasonal patch dataset (`build_basin_patches.py`) + configurable **U-Net Encoder–Decoder CNN** (`src/models/unet.py` with `Dice + Focal` loss).
- [ ] **Phase 5 (Step 3 & 4):** **Spatial Leave-One-Basin-Out CV Trainer** (`src/models/train_unet_lobo.py`) rotating across `Koshi`, `Gandaki`, `Karnali`, and `Transboundary-HMA` + self-contained **Kaggle GPU Notebook**.
- [ ] **Phase 6 (Step 5 & 6):** Climate-warming counterfactual CLI (`src/inference/predict.py`), 3-tab Streamlit simulator (`app/streamlit_app.py`), `Dockerfile`, and GitHub Actions CI.

---

## Key Dataset Citations

1. **Wang, X., & Feng, L. (2022).** *Global annual lake ice phenological dataset 1861–2099*. Figshare (`CC BY 4.0`). https://doi.org/10.6084/m9.figshare.19424801
2. **ICIMOD (2020).** *Potentially dangerous glacial lakes in the Koshi, Gandaki, and Karnali river basins*. ICIMOD RDS (`CC BY 4.0`). https://doi.org/10.26066/RDS.1971950
3. **Science Data Bank (2023).** *A dataset of glacial lakes in Nepal in 2023* (`CC BY 4.0`). https://www.scidb.cn/en/detail?dataSetId=adacc7492eb146f58732f14dab728689
4. **Shrestha, F., et al. (2023).** *A comprehensive and version-controlled database of glacial lake outburst floods in High Mountain Asia*. Earth System Science Data, 15(9), 3941–3961 (`CC BY 4.0`). https://doi.org/10.5194/essd-15-3941-2023
5. **Muñoz Sabater, J. (2019).** *ERA5-Land hourly/daily data from 1950 to present*. Copernicus Climate Change Service (C3S) / Google Earth Engine (`ECMWF/ERA5_LAND/DAILY_AGGR`).

---

## License

Released under the **MIT License** for code; external datasets retain their respective **CC BY 4.0** and **Copernicus Open Access** licenses.
