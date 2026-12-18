"""Interactive 3-Tab Streamlit Decision-Support Dashboard (Step 6).

Tabs:
    1. Central Himalaya Basin Map (200 lakes colored by basin & expansion rate)
    2. 22-Year Cryosphere Explorer & Kaggle GPU U-Net Spatial LOBO-CV Benchmarks
    3. Interactive Climate Warming & Snowfall Scenario Simulator

Launch:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.inference.predict import predict_lake_scenario
from src.utils.config import find_project_root, load_config

BASIN_COLORS: dict[str, str] = {
    "Koshi": "#d62728",
    "Gandaki": "#1f77b4",
    "Karnali": "#2ca02c",
    "Transboundary-HMA": "#9467bd",
}

st.set_page_config(
    page_title="Himalayan Lake Ice Phenology & U-Net LOBO-CV",
    page_icon="🏔️",
    layout="wide",
)


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame | None]:
    """Load processed metadata, annual panels, and saved evaluation tables."""
    root = find_project_root()
    cfg = load_config()

    meta_p = root / cfg["lake_filtering"]["output_meta_path"]
    annual_p = root / cfg["features"]["annual_panel_path"]
    v2_mm_p = root / "results" / "v2_multimodal_lobo_metrics.csv"
    real_s2_p = root / "results" / "real_s2_unet_lobo_metrics.csv"
    unet_lobo_p = root / "results" / "unet_lobo_metrics.csv"
    unet_elev_p = root / "results" / "unet_elevation_metrics.csv"
    tabular_p = root / "results" / "baseline_metrics.csv"

    return {
        "meta": pd.read_parquet(meta_p) if meta_p.is_file() else None,
        "annual": pd.read_parquet(annual_p) if annual_p.is_file() else None,
        "v2_mm": pd.read_csv(v2_mm_p) if v2_mm_p.is_file() else None,
        "real_s2": pd.read_csv(real_s2_p) if real_s2_p.is_file() else None,
        "unet_lobo": pd.read_csv(unet_lobo_p) if unet_lobo_p.is_file() else None,
        "unet_elev": pd.read_csv(unet_elev_p) if unet_elev_p.is_file() else None,
        "tabular": pd.read_csv(tabular_p) if tabular_p.is_file() else None,
    }


def render_folium_basin_map(meta_df: pd.DataFrame, annual_df: pd.DataFrame | None) -> folium.Map:
    """Build interactive Central Himalaya Folium map sized by expansion and colored by basin."""
    center_lat = float(meta_df["latitude"].mean()) if len(meta_df) else 28.6
    center_lon = float(meta_df["longitude"].mean()) if len(meta_df) else 85.0
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles="CartoDB positron")

    mean_bue_map: dict[str, float] = {}
    if annual_df is not None and "BUE_doy" in annual_df.columns:
        mean_bue_map = annual_df.groupby("lake_id")["BUE_doy"].mean().to_dict()

    for _, row in meta_df.iterrows():
        basin = str(row.get("basin", "Koshi"))
        color = BASIN_COLORS.get(basin, "#444444")
        exp_pct = float(row.get("expansion_rate_pct", 0.0))
        radius = float(max(4.0, min(14.0, 4.5 + max(0.0, exp_pct) * 0.45)))
        bue_val = mean_bue_map.get(str(row["lake_id"]), None)
        bue_txt = f"DOY {bue_val:.1f}" if bue_val is not None else "N/A"

        popup_html = (
            f"<b>{row.get('name', row['lake_id'])}</b> ({row['lake_id']})<br>"
            f"Basin: <b>{basin}</b><br>"
            f"Type: {row.get('lake_type', 'N/A')}<br>"
            f"Elevation: {row.get('elevation_m', 0):.0f} m<br>"
            f"Area (2022): {row.get('area_2022_km2', 0):.2f} km²<br>"
            f"2016→2022 Expansion: <b>{exp_pct:+.2f}%</b><br>"
            f"Mean Ice-Off: {bue_txt}"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.72,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{row.get('name', row['lake_id'])} ({basin}, {row.get('elevation_m', 0):.0f}m)",
        ).add_to(fmap)

    return fmap


def main() -> None:
    root = find_project_root()
    data = load_dashboard_data()
    meta_df = data["meta"]
    annual_df = data["annual"]

    st.title("🏔️ Himalayan Lake Ice Phenology & U-Net Spatial LOBO-CV")
    st.caption(
        "Central Himalaya (26.5°N–31.5°N, 80.0°E–89.0°E) | "
        "4-Stage Encoder–Decoder U-Net + Spatial Leave-One-Basin-Out CV + ERA5-Land Cryosphere Forecasting (2002–2024)"
    )

    if meta_df is None or annual_df is None:
        st.error(
            "Processed datasets not found. Run `python -m src.pipeline --stage all` first to generate "
            "`data/processed/himalayan_lakes_meta.parquet` and `data/processed/annual_panel.parquet`."
        )
        return

    # Sidebar Controls & Artifact Status
    with st.sidebar:
        st.header("Filters & Model Artifacts")
        selected_basins = st.multiselect(
            "River Basins",
            options=sorted(meta_df["basin"].unique().tolist()),
            default=sorted(meta_df["basin"].unique().tolist()),
        )
        elev_min, elev_max = int(meta_df["elevation_m"].min()), int(meta_df["elevation_m"].max())
        elev_range = st.slider("Elevation Band (m)", elev_min, elev_max, (elev_min, elev_max))

        st.divider()
        st.subheader("Artifact Status")
        v2_pts = list((root / "models" / "unet_v2_multimodal").glob("*.pt")) if (root / "models" / "unet_v2_multimodal").exists() else []
        real_pts = list((root / "models" / "unet_real_s2_lobo").glob("*.pt")) if (root / "models" / "unet_real_s2_lobo").exists() else []
        st.write(f"• v2 Multimodal (S2+S1 SAR) Weights: **{len(v2_pts)}**")
        st.write(f"• v1 Real Sentinel-2 Weights: **{len(real_pts)}**")
        st.write(f"• Lakes Monitored: **{len(meta_df)}**")
        st.write(f"• Annual Panel Rows: **{len(annual_df):,}**")

    filtered_meta = meta_df[
        meta_df["basin"].isin(selected_basins)
        & meta_df["elevation_m"].between(elev_range[0], elev_range[1])
    ].copy()

    tab1, tab2, tab3 = st.tabs(
        [
            "🗺️ 1. Basin Map & Expansion",
            "🛰️ 2. U-Net LOBO-CV & 22-Yr Trends",
            "🌡️ 3. Climate Warming Simulator",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Interactive Central Himalaya Basin Map
    # ------------------------------------------------------------------
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filtered Lakes", f"{len(filtered_meta)}")
        c2.metric("Mean Elevation", f"{filtered_meta['elevation_m'].mean():.0f} m" if len(filtered_meta) else "—")
        c3.metric("Mean 2016→2022 Expansion", f"{filtered_meta['expansion_rate_pct'].mean():+.2f}%" if len(filtered_meta) else "—")
        c4.metric("Max Lake Expansion", f"{filtered_meta['expansion_rate_pct'].max():+.2f}%" if len(filtered_meta) else "—")

        fmap = render_folium_basin_map(filtered_meta, annual_df)
        components.html(fmap._repr_html_(), height=500)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_exp = px.box(
                filtered_meta,
                x="basin",
                y="expansion_rate_pct",
                color="basin",
                color_discrete_map=BASIN_COLORS,
                title="2016→2022 Lake Area Expansion Rate (%) by Basin",
                labels={"expansion_rate_pct": "Expansion Rate (%)", "basin": "River Basin"},
            )
            st.plotly_chart(fig_exp, use_container_width=True)
        with col_r:
            fig_elev = px.histogram(
                filtered_meta,
                x="elevation_m",
                color="basin",
                nbins=25,
                color_discrete_map=BASIN_COLORS,
                title="Elevation Distribution Across Central Himalaya Basins",
                labels={"elevation_m": "Elevation (m)", "basin": "River Basin"},
            )
            st.plotly_chart(fig_elev, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: 22-Year Cryosphere Explorer & Kaggle GPU U-Net LOBO-CV
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("22-Year Lake Ice Phenology & Runoff Explorer (2002–2024)")
        lake_options = (
            meta_df.sort_values("lake_id")
            .apply(lambda r: f"{r['lake_id']} — {r['name']} ({r['basin']}, {int(r['elevation_m'])}m)", axis=1)
            .tolist()
        )
        chosen_label = st.selectbox("Select Lake to Inspect", lake_options, index=0)
        chosen_id = chosen_label.split(" — ")[0]
        lake_ts = annual_df[annual_df["lake_id"].astype(str) == chosen_id].sort_values("year")

        tcol1, tcol2 = st.columns(2)
        with tcol1:
            fig_bue = px.line(
                lake_ts,
                x="year",
                y="BUE_doy",
                markers=True,
                title=f"Spring Ice Break-Up Date (BUE_doy) — {chosen_label}",
                labels={"year": "Year", "BUE_doy": "Break-Up Day of Year"},
            )
            st.plotly_chart(fig_bue, use_container_width=True)
        with tcol2:
            lake_ts_mm = lake_ts.copy()
            lake_ts_mm["premonsoon_runoff_anomaly_mm"] = lake_ts_mm["premonsoon_runoff_anomaly"] * 1000.0
            fig_run = px.bar(
                lake_ts_mm,
                x="year",
                y="premonsoon_runoff_anomaly_mm",
                color="mam_temp_anomaly",
                color_continuous_scale="RdBu_r",
                title="Pre-Monsoon Runoff Anomaly (mm) Colored by Spring Warming (°C)",
                labels={"premonsoon_runoff_anomaly_mm": "Runoff Anomaly (mm)", "mam_temp_anomaly": "MAM Temp Anom (°C)"},
            )
            st.plotly_chart(fig_run, use_container_width=True)

        st.divider()
        st.subheader("v2 Multimodal (13-Ch Sentinel-2 + Sentinel-1 SAR + DEM Slope) — 2,400 Real Chips")
        if data["v2_mm"] is not None:
            st.dataframe(
                data["v2_mm"][
                    ["model", "fold", "held_out_region", "n_test_chips", "water_iou", "water_dice", "precision", "recall"]
                ],
                use_container_width=True,
                hide_index=True,
            )
            v2_lc = root / "results" / "v2_multimodal_learning_curves.png"
            if v2_lc.is_file():
                st.image(str(v2_lc), caption="v2 Multimodal Learning Curves (4 Unseen Himalayan Regions)", use_container_width=True)
            seg_dir = root / "results" / "segmentation"
            v2_imgs = sorted(seg_dir.glob("v2_heldout_*.png")) if seg_dir.exists() else []
            if v2_imgs:
                st.subheader("v2 Cloud-Piercing Unseen Himalayan Region Galleries (S2 RGB | S1 SAR | DEM Slope | Pred)")
                gcols = st.columns(2)
                for idx, img_p in enumerate(v2_imgs):
                    with gcols[idx % 2]:
                        st.image(str(img_p), caption=img_p.stem.replace("_", " ").title(), use_container_width=True)
        elif data["real_s2"] is not None:
            st.dataframe(
                data["real_s2"][
                    ["model", "channel_mode", "fold", "held_out_region", "n_test_chips", "water_iou", "water_dice", "precision", "recall"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Extract Kaggle GPU outputs into `results/` to display real-satellite benchmarks.")

        if data["tabular"] is not None:
            st.subheader("Downstream Cryosphere Tabular Forecasting (Temporal & Spatial LOBO-CV)")
            st.dataframe(data["tabular"], use_container_width=True, hide_index=True)

        with st.expander("Synthetic 3-Class Prototype Verification (kaggle_unet_lobo.ipynb)", expanded=False):
            if data["unet_lobo"] is not None:
                st.dataframe(
                    data["unet_lobo"][
                        ["channel_mode", "fold", "held_out_basin", "miou", "lake_water_ice_miou", "dice_water", "dice_ice", "owf_mae"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            lc_img = root / "results" / "unet_lobo_learning_curves.png"
            if lc_img.is_file():
                st.image(str(lc_img), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Climate Warming & Snowfall Scenario Simulator
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Counterfactual Climate Warming & Winter Snowfall Simulator")
        sc1, sc2, sc3 = st.columns([2, 1, 1])
        with sc1:
            sim_label = st.selectbox("Target Lake", lake_options, index=0, key="sim_lake")
            sim_id = sim_label.split(" — ")[0]
        with sc2:
            temp_delta = st.slider("Air Temperature Shift (°C)", -1.0, 4.0, 2.0, step=0.25)
        with sc3:
            snow_delta = st.slider("Winter (DJF) Snowfall Shift (%)", -40.0, 40.0, -15.0, step=5.0)

        try:
            res = predict_lake_scenario(lake_id=sim_id, temp_delta_c=temp_delta, snow_delta_pct=snow_delta)
            ph = res["phenology_forecast"]
            rn = res["runoff_forecast"]
            un = res["unet_lobo_validation"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Projected Ice-Off Date",
                ph["projected_ice_off_date"],
                delta=f"{ph['ice_off_shift_days']:+.1f} days vs {ph['baseline_ice_off_date']}",
                delta_color="inverse",
            )
            k2.metric(
                "Spring Open-Water Gain",
                f"{ph['spring_open_water_gain_days']:+.1f} days",
            )
            k3.metric(
                "Pre-Monsoon Runoff Shift",
                f"{rn['runoff_delta_mm']:+.2f} mm",
                delta=f"{rn['runoff_delta_pct']:+.1f}% vs baseline",
            )
            k4.metric(
                f"Unseen-Basin U-Net ({res['basin']})",
                f"mIoU {un['heldout_miou']:.4f}" if un["heldout_miou"] is not None else "N/A",
            )

            st.info(f"**Cryosphere Risk Signal:** {res['cryosphere_risk_signal']}")

            # Multi-warming sensitivity sweep (+0C to +4C)
            temps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
            sweep = [predict_lake_scenario(lake_id=sim_id, temp_delta_c=t, snow_delta_pct=snow_delta) for t in temps]
            sweep_df = pd.DataFrame(
                {
                    "temp_delta_c": temps,
                    "projected_bue_doy": [s["phenology_forecast"]["projected_bue_doy"] for s in sweep],
                    "runoff_delta_mm": [s["runoff_forecast"]["runoff_delta_mm"] for s in sweep],
                }
            )
            fig_sw = go.Figure()
            fig_sw.add_trace(
                go.Scatter(
                    x=sweep_df["temp_delta_c"],
                    y=sweep_df["projected_bue_doy"],
                    mode="lines+markers",
                    name="Projected Ice-Off DOY",
                )
            )
            fig_sw.update_layout(
                title=f"Warming Sensitivity Curve ({res['name']} | DJF Snowfall {snow_delta:+.0f}%)",
                xaxis_title="Air Temperature Shift (°C)",
                yaxis_title="Projected Break-Up Day of Year (BUE_doy)",
            )
            st.plotly_chart(fig_sw, use_container_width=True)
        except FileNotFoundError as exc:
            st.warning(str(exc))


if __name__ == "__main__":
    main()
