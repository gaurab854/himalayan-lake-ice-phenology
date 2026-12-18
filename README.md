# Himalayan Lake Ice Phenology & Multimodal Glacial Lake Segmentation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Models: HimalayanUNet & ResNet34-UNet++](https://img.shields.io/badge/Models-U--Net%20%26%20ResNet34--UNet%2B%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Validation: 4-Region Spatial CV](https://img.shields.io/badge/Validation-Leave--One--Region--Out%20CV-2ea44f)](#real-world-accuracy-summary)
[![Sensors: S2 + S1 SAR + DEM + MODIS + ERA5](https://img.shields.io/badge/Sensors-Sentinel--2%20%7C%20Sentinel--1%20SAR%20%7C%20DEM%20%7C%20ERA5-4285F4)](docs/DATASETS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

**A multimodal satellite AI (optical Sentinel-2 + cloud-piercing Sentinel-1 SAR radar + 30 m Copernicus DEM slope) and cryosphere forecasting system that maps Himalayan glacial lakes in completely unseen mountain regions (`92.1%` IoU / `95.9%` Dice blind-tested on Nepal), tracks accelerating ice melt (`2002–2024`), and projects spring meltwater surges under climate warming.**

> **Honest Scope:** This system does *not* predict exact glacial-lake burst (GLOF) dates (which require sudden physical triggers like ice avalanches or moraine failure). Instead, it provides **all-weather satellite lake mapping, early-warning risk screening, spring ice-melt forecasting, and pre-monsoon meltwater planning**.

---

## Key Project Outcomes & Findings

1. **Multimodal Satellite AI (`S2 + S1 SAR + DEM Slope`) Reaches `86.4%` Mean IoU / `92.7%` Mean Dice Across `2,400` Real Unseen Himalayan Scenes**
   - Evaluated via strict **4-Fold Spatial Leave-One-Region-Out CV** on **2,400 real 10 m satellite chips** ([CryoSentinel-GLOF v3](https://huggingface.co/datasets/abzal-glw/cryosentinel-glof-v3)), fusing **13 physical channels** (`S2 B02/B03/B04/B05/B08/B11/B12 + NDWI + MNDWI + 30 m DEM + DEM Slope + Sentinel-1 SAR VV & VH`) lifted accuracy dramatically across every unseen Himalayan zone:
   - **Blind Nepal (`central_himalaya`, 600 unseen chips):** **`92.1%` IoU / `95.9%` Dice** (`96.1%` Precision, `95.6%` Recall) without ever training on Nepal (`+16.4` IoU points above textbook NDWI).
   - **Cloud-Piercing Radar Breakthrough in `eastern_himalaya`:** Adding **Sentinel-1 SAR radar (`VV/VH`) + flat-lake DEM Slope (`0°`)** boosted cloudy Eastern Himalaya from **`58.5%` IoU (v1 optical-only) &rarr; `87.8%` IoU / `93.5%` Dice (`+29.3` IoU jump!)**, seeing straight through monsoon clouds where NDWI fails (`0.003–0.288` IoU).
   - **Lean Custom Architecture Wins Overall Cross-Domain Generalization:** Our custom 13-channel **`HimalayanUNet` v2** achieved the highest 4-region average (**`86.4%` IoU / `92.7%` Dice**, beating NDWI by **`+18.2` IoU points**), outperforming heavier ImageNet-pretrained `ResNet34-UNet++` (`84.8%` IoU) on arid `tibetan_plateau` transfer (`79.9%` vs. `71.1%` IoU).
   - **Honest Sim-to-Real Lesson:** An early synthetic-trained U-Net scored `1.000` on synthetic ellipses yet collapsed to **`0.005–0.009` IoU** on real Sentinel-2 images, proving real multimodal satellite training is essential.

2. **100% Real MODIS Ice-Off + Real ECMWF ERA5 Weather Forecasting (`87,660` Real Daily Rows)**
   - On **100% real MODIS observed ice break-up dates** (Wang & Feng 2022, `std = 42.1 days`) + **real ECMWF ERA5 daily weather** (`2002–2020`), `HistGBDT` predicts unseen future years (`2016–2020`) within **`11.2 days` MAE (`R² = 0.888`)** — beating both persistence (`18.7 days`, `R² = 0.673`) and linear Ridge (`18.2 days`, `R² = 0.739`).
   - On completely unseen real lakes (4-Fold Spatial CV), `HistGBDT` retains predictive skill (`R² = 0.537`) while linear Ridge fails (`R² = -0.476`).

3. **Earlier Thaw, Fast-Growing Glacial Lakes & `+2.0 °C` Warming Projections (`200` Central Himalaya Lakes)**
   - **Earlier Melting (`2002–2024`):** Spring ice break-up advanced **`~9.7 days` earlier** (`May 11 → May 1`).
   - **Rapid Glacial Lake Expansion (`2016 → 2022`):** Proglacial lakes grew **`+7.5% to +8.9%`** across Nepal's river basins — led by **Lower Barun (`+17.6%`)**, **Imja Tsho (`+13.3%`)**, **Tsho Rolpa (`+9.1%`)**, and **Thulagi (`+4.4%`)** *(while stable tectonic lakes like Rara and Paiku Tso remained flat)*.
   - **Under `+2.0 °C` Warming & `-15%` Winter Snow:** High-risk glacial lakes thaw another **`6–9 days` earlier** with up to **`+23%` more pre-monsoon meltwater** (e.g., Tsho Rolpa: Apr 22 &rarr; Apr 16, `+14.5 mm` runoff).

---

## Real-World Accuracy Summary

### 1. v2 Multimodal Satellite AI (`2,400` Real 10 m Chips: Sentinel-2 + Sentinel-1 SAR + DEM Slope, 4× TTA)

| Unseen Himalayan Region (Hidden in Training) | Chips | NDWI Formula IoU (Dice) | v1 Optical+DEM (`7-ch`) IoU | **`ResNet34-UNet++` (`13-ch`)** IoU (Dice) | **`HimalayanUNet` v2 (`13-ch`)** IoU (Dice) | **v2 Ensemble + TTA** IoU (Dice) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Western Himalaya** | 600 | `0.709` (`0.829`) | `0.745` | `0.890` (`0.942`) | **`0.895` (`0.944`)** | `0.895` (`0.944`) |
| **Central Himalaya *(Blind Nepal)*** | 600 | `0.756` (`0.861`) | `0.831` | `0.920` (`0.959`) | `0.911` (`0.953`) | **`0.921` (`0.959`)** |
| **Eastern Himalaya** *(Monsoon Clouds)* | 600 | `0.579` (`0.734`) | `0.585` | `0.871` (`0.931`) | `0.852` (`0.920`) | **`0.878` (`0.935`)** |
| **Tibetan Plateau** *(Transboundary-HMA)* | 600 | `0.686` (`0.814`) | `0.764` | `0.711` (`0.831`) | **`0.799` (`0.888`)** | `0.747` (`0.855`) |
| **4-Region Unseen Mean** | **2,400** | **`0.683` (`0.810`)** | **`0.731`** | **`0.848` (`0.916`)** | **`0.864` (`0.927`)** | **`0.860` (`0.923`)** |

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

## Core Components & Documentation

- **Beginner's Complete Guide:** [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) — plain-English explanation of all concepts, abbreviations, findings, real-world uses, and future roadmap.
- **Model & Pipeline Code:** `src/models/unet.py`, `src/models/eval_real_s2.py` *(supports both v1 7-ch and v2 13-ch multimodal S2+S1 SAR + 4× TTA)*, `src/models/train_unet_lobo.py`, `src/models/train_tabular.py`, `src/features/build_features.py`, `src/pipeline.py`.
- **Warming Simulator CLI & Dashboard:** `src/inference/predict.py` and 3-tab interactive Streamlit app (`app/streamlit_app.py`).
- **Quality & Privacy Guard:** 46 unit/anti-leakage tests (`tests/`), GitHub Actions CI (`.github/workflows/ci.yml`), `Dockerfile`, and strict `.gitignore` *(raw/processed datasets, trained `.pt`/`.pkl` weights, training `.ipynb` notebooks, `.docx` exports, and secrets remain strictly local and are excluded from Git)*.

---

## Quickstart

```bash
# 1. Setup & run smoke pipeline + all 46 unit/anti-leakage tests
pip install -r requirements.txt
python -m src.pipeline --stage all --smoke-test
python -m pytest -v

# 2. Run +2.0 C warming scenario CLI on spotlight Himalayan lakes
python -m src.inference.predict --batch-spotlight --temp-delta 2.0 --snow-delta -15

# 3. Launch 3-tab interactive dashboard
streamlit run app/streamlit_app.py
```

---

## Open Data Citations & License

- **CryoSentinel-GLOF v3:** Hugging Face (`abzal-glw/cryosentinel-glof-v3`, DOI `10.57967/hf/8823`) — Sentinel-2 L2A, Sentinel-1 SAR GRD & Copernicus 30 m DEM.
- **MODIS Lake Ice Phenology:** Wang, X., & Feng, L. (2022), Figshare (`CC BY 4.0`, DOI `10.6084/m9.figshare.19424801`).
- **Glacial Lake Inventories & ERA5:** ICIMOD RDS (`CC BY 4.0`), SciDB Nepal 2023 (`CC BY 4.0`), ESSD HMA GLOF DB (`CC BY 4.0`), Copernicus ERA5-Land. Full audit in [`docs/DATASETS.md`](docs/DATASETS.md).
- **License:** MIT License for source code; external datasets retain their original open licenses.
