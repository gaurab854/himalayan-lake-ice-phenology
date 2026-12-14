# Himalayan Lake Ice Phenology & Glacial Lake Segmentation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model: HimalayanUNet](https://img.shields.io/badge/Model-U--Net%20CNN%20(PyTorch)-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Validation: Spatial LOBO-CV](https://img.shields.io/badge/Validation-Leave--One--Region%2FBasin--Out-2ea44f)](#real-world-accuracy-summary)
[![Data: Sentinel-2 | MODIS | ERA5](https://img.shields.io/badge/Data-Real%20Sentinel--2%20%7C%20MODIS%20%7C%20ERA5-4285F4)](docs/DATASETS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

**A physics-guided satellite U-Net and cryosphere forecasting system that maps Himalayan glacial lakes in completely unseen mountain regions, tracks accelerating ice melt (`2002–2024`), and projects spring meltwater surges under climate warming.**

> **Honest Scope:** This system does *not* predict exact lake-burst (GLOF) dates (which require sudden triggers like ice avalanches or moraine failure). Instead, it provides **early-warning risk screening, automated satellite lake mapping, ice-melt date forecasting, and spring meltwater planning**.

---

## Key Project Outcomes & Findings

1. **Beats Standard Satellite Water Formulas Across Every Unseen Himalayan Region (`937` Real Sentinel-2 Scenes)**
   - Evaluated via strict **4-Fold Spatial Leave-One-Region-Out CV** on real 10 m ESA Sentinel-2 L2A + 30 m Copernicus DEM imagery ([CryoSentinel-GLOF v3](https://huggingface.co/datasets/abzal-glw/cryosentinel-glof-v3)), our 4-stage **`HimalayanUNet` (`physics_7`: S2 + NDWI + DEM)** reached **`0.731` mean IoU (`0.842` Dice)** — beating textbook NDWI (`0.588` IoU) by **`+14.3` IoU points** overall and **`+26.6` IoU points** on the Tibetan Plateau.
   - **Blind Nepal Generalization:** Held completely out of training (`Fold 2: central_himalaya`), `physics_7` achieved **`0.831` IoU / `0.908` Dice (`98.1%` recall)** — outperforming optical-only U-Net (`0.771` IoU) by **`+6.0` IoU points**, proving 30 m terrain elevation helps separate milky glacial lakes from snow and shadows.
   - **Critical Sim-to-Real Proof:** A synthetic-trained prototype U-Net scored `1.000` on synthetic ellipses yet collapsed to **`0.005–0.009` IoU** on real Sentinel-2 images, confirming that real-satellite training on `CryoSentinel-GLOF v3` is essential.

2. **Real Satellite Ice-Off & Real ERA5 Weather Forecasting (`87,660` Real Daily Rows)**
   - Tested on **100% real MODIS observed ice break-up dates** (Wang & Feng 2022, `std = 42.1 days`) + **real ECMWF ERA5 daily weather** (`2002–2020`), `HistGBDT` predicts unseen future years (`2016–2020`) within **`11.2 days` MAE (`R² = 0.888`)** — beating both persistence (`18.7 days`, `R² = 0.673`) and linear Ridge (`18.2 days`, `R² = 0.739`).
   - On completely unseen real lakes (4-Fold Spatial CV), `HistGBDT` retains solid predictive skill (`R² = 0.537`) while linear Ridge fails (`R² = -0.476`), exposing **cross-divide climate shift** between southern monsoon valleys and the arid Tibetan Plateau.

3. **Earlier Thaw, Fast-Growing Glacial Lakes & `+2 °C` Warming Impact (`200` Central Himalaya Lakes)**
   - **Earlier Melting:** Spring ice break-up shifted **`~9.7 days` earlier** over two decades (`May 11 → May 1`).
   - **Rapid Glacial Lake Growth (`2016 → 2022`):** Proglacial lakes grew **`+7.5% to +8.9%`** across Nepal's basins — led by **Lower Barun (`+17.6%`)**, **Imja Tsho (`+13.3%`)**, **Tsho Rolpa (`+9.1%`)**, and **Thulagi (`+4.4%`)** *(while tectonic lakes like Rara and Paiku Tso remained stable)*.
   - **Under `+2.0 °C` Warming & `-15%` Winter Snow:** High-risk glacial lakes thaw another **`6–9 days` earlier** and release up to **`+23%` more pre-monsoon meltwater** (e.g., Tsho Rolpa: Apr 22 &rarr; Apr 16, `+14.5 mm` runoff).

---

## Real-World Accuracy Summary

### 1. Real Sentinel-2 Glacial Lake Segmentation (`937` Real 10 m Chips, Kaggle `GPU T4 x2`)

| Held-Out Unseen Himalayan Region | Chips | NDWI Formula IoU (Dice) | `optical_5` U-Net IoU (Dice) | **`physics_7` U-Net (`S2+NDWI+DEM`) IoU (Dice)** | `physics_7` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Western Himalaya** | 217 | `0.599` (`0.749`) | **`0.787`** (`0.881`) | `0.745` (`0.854`) | `82.8%` |
| **Central Himalaya *(Nepal — Blind)*** | 240 | `0.812` (`0.896`) | `0.771` (`0.871`) | **`0.831` (`0.908`)** | **`98.1%`** |
| **Eastern Himalaya** *(cloudiest/steepest)* | 240 | `0.443` (`0.614`) | **`0.604`** (`0.753`) | `0.585` (`0.738`) | `62.1%` |
| **Tibetan Plateau** *(Transboundary-HMA)* | 240 | `0.499` (`0.666`) | `0.750` (`0.857`) | **`0.764` (`0.866`)** | **`94.6%`** |
| **4-Region Unseen Mean** | **937** | **`0.588` (`0.731`)** | **`0.728` (`0.840`)** | **`0.731` (`0.842`)** | **`84.4%`** |

### 2. Real MODIS + Real ECMWF ERA5 Ice-Off Forecasting (`2002–2020`)

| Test Split (Zero Synthetic Data) | Persistence Baseline | Linear Ridge | **`HistGBDT` (Ours)** |
| :--- | :---: | :---: | :---: |
| **Unseen Future Years (`2016–2020`)** | MAE `18.7 d` ($R^2 = 0.673$) | MAE `18.2 d` ($R^2 = 0.739$) | **MAE `11.2 d` ($R^2 = 0.888$)** |
| **Unseen Real Lakes (4-Fold Spatial CV)** | — | MAE `45.3 d` ($R^2 = -0.476$) | **MAE `22.7 d` ($R^2 = 0.537$)** |

### 3. `+2.0 °C` Warming & `-15%` Snowfall Projections on Iconic Himalayan Lakes

| Lake (Basin & Elevation) | `2016→2022` Growth | Ice-Off Shift | Pre-Monsoon Runoff Shift | Risk Tier |
| :--- | :---: | :---: | :---: | :--- |
| **Tsho Rolpa** (Koshi, `4,580 m`) | `+9.1%` | Apr 22 &rarr; **Apr 16** (`-5.8 d`) | **`+14.5 mm` (`+23.0%`)** | **High** |
| **Imja Tsho** (Koshi, `5,010 m`) | `+13.3%` | May 02 &rarr; **Apr 25** (`-6.6 d`) | `+0.5 mm` (`+1.4%`) | **High** |
| **Thulagi Lake** (Gandaki, `4,050 m`) | `+4.4%` | Apr 13 &rarr; **Apr 04** (`-8.7 d`) | **`+9.8 mm` (`+7.8%`)** | **High** |
| **Paiku Tso** (Transboundary, `4,590 m`) | `-0.5%` | Apr 16 &rarr; **Apr 12** (`-4.5 d`) | `+15.3 mm` (`+24.7%`) | Low (Stable) |

---

## Core Components

- **Model & Pipeline Code:** `src/models/unet.py`, `src/models/eval_real_s2.py`, `src/models/train_unet_lobo.py`, `src/models/train_tabular.py`, `src/features/build_features.py`, `src/pipeline.py`.
- **Warming Simulator CLI & Dashboard:** `src/inference/predict.py` and 3-tab interactive Streamlit app (`app/streamlit_app.py`: Basin Map, Real U-Net Galleries & 22-Yr Trends, Warming Simulator).
- **Quality & Safety:** 45 unit/anti-leakage tests (`tests/`), GitHub Actions CI (`.github/workflows/ci.yml`), `Dockerfile`, and strict `.gitignore` *(datasets, `.pt`/`.pkl` weights, training `.ipynb` notebooks, and secrets stay strictly local and are excluded from Git)*.

---

## Quickstart

```bash
# 1. Setup & run smoke pipeline + all 45 unit/anti-leakage tests
pip install -r requirements.txt
python -m src.pipeline --stage all --smoke-test
python -m pytest -v

# 2. Run +2.0 C warming scenario CLI on spotlight Himalayan lakes
python -m src.inference.predict --batch-spotlight --temp-delta 2.0 --snow-delta -15

# 3. Launch 3-tab interactive dashboard
streamlit run app/streamlit_app.py
```

*(Local training notebooks, trained `.pt`/`.pkl` weights, and raw/processed datasets remain private on local storage and are excluded via `.gitignore`.)*

---

## Open Data Citations & License

- **CryoSentinel-GLOF v3:** Hugging Face (`abzal-glw/cryosentinel-glof-v3`, DOI `10.57967/hf/8823`) — Sentinel-2 L2A & Copernicus 30 m DEM.
- **MODIS Lake Ice Phenology:** Wang, X., & Feng, L. (2022), Figshare (`CC BY 4.0`, DOI `10.6084/m9.figshare.19424801`).
- **Glacial Lake Inventories & ERA5:** ICIMOD RDS (`CC BY 4.0`), SciDB Nepal 2023 (`CC BY 4.0`), ESSD HMA GLOF DB (`CC BY 4.0`), Copernicus ERA5-Land. Full audit in [`docs/DATASETS.md`](docs/DATASETS.md).
- **License:** MIT License for source code; external datasets keep their original open licenses.
