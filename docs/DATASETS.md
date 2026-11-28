# Himalayan Lake Ice Phenology - Dataset Catalog & Copyright Assessment

This document provides a detailed legal, licensing, and scientific evaluation of candidate datasets for the Central Himalaya Lake Ice Phenology and Sentinel-2 Segmentation project.

---

## 1. Summary of Candidate Datasets & Copyright Evaluation

| Dataset Name | Source / Provider | License | Copyright / Access Status | Included in Pipeline? | Reason / Action |
|---|---|---|---|---|---|
| **Global Annual Lake Ice Phenological Dataset (1861–2099)** | Figshare (Xinchi Wang & Lian Feng, 2022) | **CC BY 4.0** | **Open Access** (No restrictive copyright) | **YES** | Spatially filter to Central Himalaya `lat: [26.5, 31.5]`, `lon: [80.0, 89.0]` for phenology ground truth. |
| **Potentially Dangerous Glacial Lakes in Koshi, Gandaki, Karnali** | ICIMOD RDS (Sudan Bikash Maharjan, 2020) | **CC BY 4.0** | **Open Access** (No restrictive copyright) | **YES** | Directly targets our study basins (`Koshi`, `Gandaki`, `Karnali`) with lake polygons and risk classifications. |
| **Glacial Lakes in Nepal in 2023** | Science Data Bank (SciDB: `adacc7492eb146f58732f14dab728689`) | **CC BY 4.0** | **Open Access** (No restrictive copyright) | **YES** | 2,578 Sentinel-2 extracted glacial lake boundaries mapped via DeepLabV3+ with 17 attributes. |
| **ERA5-Land Hourly & Daily Reanalysis** | Copernicus Climate Data Store (CDS) / Google Earth Engine | **Copernicus Open Licence** | **Open Access** (Worldwide, free, academic & commercial with attribution) | **YES** | Daily and hourly climate drivers (temperature, snow depth, precipitation, solar radiation) extracted via GEE. |
| **Database of GLOFs in High Mountain Asia** | Earth System Science Data (ESSD 2023, Shrestha et al.) | **CC BY 4.0** | **Open Access** (No restrictive copyright) | **YES** | Historical GLOF event inventory and lake expansion records across High Mountain Asia. |
| **Inventory of Glacial Lakes in HMA (2016 & 2022)** | Zenodo (`15324307`) | Custom / Restricted | **Restricted Access** (Requires Author Request on Zenodo) | **NO (Flagged)** | Metadata is public, but raw data download requires authorization on Zenodo. Excluded from automated CI ingestion until authorized. |
| **NLM Dataset Catalog Query (`0001940050`)** | National Library of Medicine | N/A | External biomedical index query | **N/A** | NLM catalog hosts biomedical records; cryospheric lake data is sourced directly from open providers above (ICIMOD, Figshare, Copernicus). |

---

## 2. Ingestion Rules for Open Datasets

In accordance with user instructions to **take datasets if no copyright**:
1. Only datasets with verified open licenses (**CC BY 4.0** or **Copernicus Open Access Licence**) are ingested automatically by `src/data/ingestion.py`.
2. Any restricted dataset (such as Zenodo record 15324307) is flagged with `is_open: false` in `configs/config.yaml` and blocked by `verify_open_license()` to prevent unauthorized automated pulling.
3. Global datasets (e.g. Figshare 74,245 lakes) are cropped using `filter_by_bounding_box()` to our Central Himalaya domain:
   - **Latitude**: `[26.5, 31.5]`
   - **Longitude**: `[80.0, 89.0]`
4. Vector datasets are partitioned and filtered by the study river basins:
   - **Koshi Basin**
   - **Gandaki Basin**
   - **Karnali Basin**

---

## 3. Data Citations and Attribution

### Figshare - Global Annual Lake Ice Phenological Dataset
> Wang, X., & Feng, L. (2022). *Global annual lake ice phenological dataset 1861-2099* [Data set]. Figshare. https://doi.org/10.6084/m9.figshare.19424801. Licensed under CC BY 4.0.

### ICIMOD - Glacial Lakes in Koshi, Gandaki, and Karnali
> ICIMOD. (2020). *Potentially dangerous glacial lakes in the Koshi, Gandaki, and Karnali river basins of Nepal, the Tibet Autonomous Region of China, and India* [Data set]. International Centre for Integrated Mountain Development (ICIMOD). https://doi.org/10.26066/RDS.1971950. Licensed under CC BY 4.0.

### SciDB - Glacial Lakes in Nepal 2023
> Science Data Bank. (2023). *A dataset of glacial lakes in Nepal in 2023* [Data set]. Computer Network Information Center, Chinese Academy of Sciences. https://www.scidb.cn/en/detail?dataSetId=adacc7492eb146f58732f14dab728689. Licensed under CC BY 4.0.

### Copernicus Climate Change Service (ERA5-Land)
> Muñoz Sabater, J. (2019). *ERA5-Land hourly data from 1950 to present*. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). Generated using Copernicus Climate Change Service information [2026].

### ESSD - High Mountain Asia GLOF Database
> Shrestha, F., Steiner, J. F., Shrestha, R., Dhungel, Y., Joshi, S. P., Inglis, S., Ashraf, A., Wali, S., Walizada, K. M., & Zhang, T. (2023). *A comprehensive and version-controlled database of glacial lake outburst floods in High Mountain Asia*. Earth System Science Data, 15(9), 3941–3961. https://doi.org/10.5194/essd-15-3941-2023. Licensed under CC BY 4.0.
