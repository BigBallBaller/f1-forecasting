"""
dashboard.py
============
Streamlit dashboard for the F1 Championship Forecasting System.

Three pages:
  1. Season Forecast    — constructor standings + probability distributions
  2. Driver Deep Dive   — per-driver feature profile, SHAP waterfall, lap delta
  3. Model Performance  — Baseline vs Ridge vs XGBoost RMSE comparison

Run with:
    streamlit run viz/dashboard.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

# Add project root to path so we can import from sibling packages
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="F1 Championship Forecast",
    page_icon="🏎",
    layout="wide",
    initial_sidebar_state="expanded",
)

F1_RED = "#e8002d"
F1_DARK = "#1a1a2e"

FEATURE_COLS: list[str] = [
    "avg_lap_delta_to_teammate", "avg_sector2_time", "tyre_deg_rate",
    "pit_stop_avg_ms", "quali_position_avg", "points_momentum",
    "constructor_points_per_race_rolling5", "dnf_rate_rolling",
    "weather_performance_delta", "grid_to_finish_avg",
    "rolling_avg_points_last3", "home_race_flag",
    "quali_vs_finish_delta", "constructor_reliability_score",
]


# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_forecast() -> pd.DataFrame:
    """Load the 2025 season forecast CSV."""
    path = ROOT / "forecast" / "2025_season_forecast.csv"
    if path.exists():
        return pd.read_csv(path)
    # Synthetic fallback for demo
    rng = np.random.default_rng(42)
    drivers = [
        "max_verstappen", "lando_norris", "charles_leclerc", "carlos_sainz",
        "lewis_hamilton", "george_russell", "oscar_piastri", "fernando_alonso",
        "lance_stroll", "sergio_perez", "esteban_ocon", "pierre_gasly",
        "valtteri_bottas", "zhou_guanyu", "kevin_magnussen", "nico_hulkenberg",
        "yuki_tsunoda", "daniel_ricciardo", "alexander_albon", "logan_sargeant",
    ]
    win_probs = np.sort(rng.dirichlet(np.ones(20)) * 100)[::-1]
    avg_pts = rng.uniform(20, 400, 20)
    return pd.DataFrame({
        "driver_id": drivers,
        "win_probability_pct": win_probs.round(2),
        "avg_final_points": avg_pts.round(1),
        "p10_points": (avg_pts * 0.75).round(1),
        "p50_points": (avg_pts * 0.95).round(1),
        "p90_points": (avg_pts * 1.25).round(1),
    })


@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    """Load the engineered feature matrix."""
    path = ROOT / "data" / "processed" / "features.csv"
    if path.exists():
        return pd.read_csv(path)
    # Synthetic fallback
    rng = np.random.default_rng(42)
    drivers = [
        "max_verstappen", "lando_norris", "charles_leclerc", "carlos_sainz",
        "lewis_hamilton", "george_russell", "oscar_piastri", "fernando_alonso",
        "lance_stroll", "sergio_perez", "esteban_ocon", "pierre_gasly",
        "valtteri_bottas", "zhou_guanyu", "kevin_magnussen", "nico_hulkenberg",
        "yuki_tsunoda", "daniel_ricciardo", "alexander_albon", "logan_sargeant",
    ]
    n = len(drivers) * 22 * 6  # 20 drivers × 22 races × 6 seasons
    df = pd.DataFrame({
        "driver_id": np.tile(np.repeat(drivers, 22), 6),
        "season": np.repeat(range(2018, 2024), len(drivers) * 22),
        "round": np.tile(range(1, 23), len(drivers) * 6),
        "points": np.clip(rng.normal(6, 8, n), 0, 25),
        "constructor_id": np.tile(
            np.repeat([f"team_{i // 2}" for i in range(len(drivers))], 22), 6
        ),
    })
    for col in FEATURE_COLS:
        df[col] = rng.normal(0, 1, len(df))
    return df


@st.cache_resource(show_spinner=False)
def load_xgb_model() -> Any | None:
    """Load the saved XGBoost model."""
    path = ROOT / "models" / "saved" / "xgboost_model.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_ridge_model() -> Any | None:
    """Load the saved Ridge regression model."""
    path = ROOT / "models" / "saved" / "ridge_model.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.markdown(
    f"<h1 style='color:{F1_RED}; font-size:1.4rem;'>🏎 F1 Forecast</h1>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigate",
    ["Season Forecast", "Driver Deep Dive", "Model Performance"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Stack:** FastF1 · Ergast API · XGBoost · Optuna · SHAP · Streamlit"
)


# ---------------------------------------------------------------------------
# Page 1: Season Forecast
# ---------------------------------------------------------------------------

def page_season_forecast() -> None:
    """Render the Season Forecast page."""
    st.title("2025 F1 Championship Forecast")
    st.markdown(
        "Monte Carlo simulation (1,000 iterations) combining model predictions "
        "with residual-based uncertainty. Each bar shows the median predicted "
        "final points; whiskers show the 10th–90th percentile range."
    )

    forecast_df = load_forecast()

    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Predicted Final Constructor Standings")

        # Build constructor-level aggregation
        feat_df = load_features()
        if "constructor_id" in feat_df.columns:
            driver_ctor = (
                feat_df.groupby("driver_id")["constructor_id"]
                .agg(lambda s: s.mode()[0] if len(s) > 0 else "unknown")
                .reset_index()
            )
            ctor_forecast = forecast_df.merge(driver_ctor, on="driver_id", how="left")
            ctor_forecast["constructor_id"] = ctor_forecast["constructor_id"].fillna("unknown")

            ctor_agg = (
                ctor_forecast.groupby("constructor_id")
                .agg(
                    avg_pts=("avg_final_points", "sum"),
                    win_prob=("win_probability_pct", "sum"),
                    p10=("p10_points", "sum"),
                    p90=("p90_points", "sum"),
                )
                .reset_index()
                .sort_values("avg_pts", ascending=False)
            )

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=ctor_agg["constructor_id"],
                y=ctor_agg["avg_pts"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(ctor_agg["p90"] - ctor_agg["avg_pts"]).clip(lower=0),
                    arrayminus=(ctor_agg["avg_pts"] - ctor_agg["p10"]).clip(lower=0),
                ),
                marker_color=F1_RED,
                name="Predicted Final Points",
            ))
            fig.update_layout(
                xaxis_title="Constructor",
                yaxis_title="Predicted Final Points",
                template="plotly_dark",
                height=420,
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Championship Win %")
        top5 = forecast_df.nlargest(5, "win_probability_pct")[
            ["driver_id", "win_probability_pct"]
        ]
        for _, row in top5.iterrows():
            st.metric(
                label=row["driver_id"].replace("_", " ").title(),
                value=f"{row['win_probability_pct']:.1f}%",
            )

    st.divider()
    st.subheader("Driver Points Distribution (Violin Plot)")

    # Build driver point ranges for violin plot
    rng = np.random.default_rng(42)
    violin_data: list[dict] = []
    for _, row in forecast_df.iterrows():
        # Simulate from a truncated normal using p10/p90 as proxy for σ
        sigma = (row["p90_points"] - row["p10_points"]) / 2.56
        samples = np.clip(
            rng.normal(row["p50_points"], max(sigma, 1), 200), 0, None
        )
        for s in samples:
            violin_data.append({"driver": row["driver_id"], "points": s})

    violin_df = pd.DataFrame(violin_data)
    top10_drivers = forecast_df.nlargest(10, "win_probability_pct")["driver_id"].tolist()
    violin_df = violin_df[violin_df["driver"].isin(top10_drivers)]

    fig2 = px.violin(
        violin_df,
        x="driver",
        y="points",
        box=True,
        color="driver",
        title="Predicted Final Points Distribution — Top 10 Drivers",
        template="plotly_dark",
        height=450,
    )
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2: Driver Deep Dive
# ---------------------------------------------------------------------------

def page_driver_deep_dive() -> None:
    """Render the Driver Deep Dive page."""
    st.title("Driver Deep Dive")

    features_df = load_features()
    model = load_xgb_model()
    forecast_df = load_forecast()

    driver_list = sorted(features_df["driver_id"].unique().tolist())
    selected_driver = st.selectbox("Select Driver", driver_list, index=0)

    st.divider()
    col1, col2 = st.columns(2)

    # Feature profile
    with col1:
        st.subheader(f"Feature Profile — {selected_driver.replace('_', ' ').title()}")

        driver_df = features_df[features_df["driver_id"] == selected_driver]
        feature_means = driver_df[FEATURE_COLS].mean()

        # Normalise against all drivers for radar-chart feel
        all_means = features_df[FEATURE_COLS].mean()
        all_stds = features_df[FEATURE_COLS].std().replace(0, 1)
        z_scores = ((feature_means - all_means) / all_stds).fillna(0)

        fig_profile = go.Figure(go.Bar(
            x=z_scores.values,
            y=z_scores.index.tolist(),
            orientation="h",
            marker_color=[F1_RED if v > 0 else F1_DARK for v in z_scores.values],
        ))
        fig_profile.update_layout(
            title="Feature Z-Scores vs. Field Average",
            xaxis_title="Standard Deviations from Field Mean",
            template="plotly_dark",
            height=460,
        )
        st.plotly_chart(fig_profile, use_container_width=True)
        st.caption("Red bar = above field average. Dark bar = below field average.")

    # SHAP waterfall for most recent race
    with col2:
        st.subheader("SHAP Waterfall — Most Recent Prediction")

        if model is None:
            st.warning(
                "XGBoost model not found. "
                "Run `python models/gradient_boost_model.py` to train and save it."
            )
        else:
            recent = (
                features_df[features_df["driver_id"] == selected_driver]
                .sort_values(["season", "round"])
                .tail(1)
            )
            X_one = recent[FEATURE_COLS].fillna(0)

            try:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_one)
                expected_val = float(explainer.expected_value)
                pred = float(model.predict(X_one)[0])
                sv = shap_vals[0]

                fig_wf, ax_wf = plt.subplots(figsize=(8, 6))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=sv,
                        base_values=expected_val,
                        data=X_one.values[0],
                        feature_names=FEATURE_COLS,
                    ),
                    show=False,
                    max_display=10,
                )
                ax_wf.set_title(
                    f"SHAP Waterfall — {selected_driver.replace('_', ' ').title()} "
                    f"(pred: {pred:.1f} pts)",
                    fontsize=11,
                )
                plt.tight_layout()
                st.pyplot(fig_wf)
                plt.close(fig_wf)
            except Exception as exc:
                st.error(f"SHAP computation failed: {exc}")

    st.divider()
    st.subheader("Lap Time Delta to Teammate (All Seasons)")

    lap_col = next(
        (c for c in features_df.columns if "laptimedelta" in c.lower() or "lap_delta" in c.lower()),
        "avg_lap_delta_to_teammate",
    )

    if lap_col in features_df.columns:
        lap_delta_df = features_df[features_df["driver_id"] == selected_driver].copy()
        lap_delta_df["race_label"] = (
            lap_delta_df["season"].astype(str) + " R" + lap_delta_df["round"].astype(str)
        )
        lap_delta_df = lap_delta_df.dropna(subset=[lap_col])

        if not lap_delta_df.empty:
            fig_lap = px.scatter(
                lap_delta_df,
                x="race_label",
                y=lap_col,
                color="season",
                title=f"Lap Time Delta to Teammate — {selected_driver.replace('_', ' ').title()}",
                template="plotly_dark",
                labels={lap_col: "Delta (s) — negative = faster than teammate"},
                height=350,
            )
            fig_lap.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
            fig_lap.update_xaxes(tickangle=45, tickfont_size=9)
            st.plotly_chart(fig_lap, use_container_width=True)
        else:
            st.info("No lap delta data available for this driver.")
    else:
        st.info("Lap delta feature not computed — run full FastF1 pipeline to enable.")

    # Forecast summary for the driver
    driver_row = forecast_df[forecast_df["driver_id"] == selected_driver]
    if not driver_row.empty:
        row = driver_row.iloc[0]
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Championship Win %", f"{row['win_probability_pct']:.1f}%")
        m2.metric("Median Final Points", f"{row['p50_points']:.0f}")
        m3.metric("P10 (pessimistic)", f"{row['p10_points']:.0f}")
        m4.metric("P90 (optimistic)", f"{row['p90_points']:.0f}")


# ---------------------------------------------------------------------------
# Page 3: Model Performance
# ---------------------------------------------------------------------------

def page_model_performance() -> None:
    """Render the Model Performance comparison page."""
    st.title("Model Performance Comparison")
    st.markdown(
        "Comparing Baseline (prior-season average), Ridge regression, and XGBoost "
        "on the held-out 2024 test season. Lower RMSE / MAE and higher R² = better."
    )

    # Check if comparison files exist
    figures_dir = ROOT / "reports" / "figures"

    # -----------------------------------------------------------------------
    # Metrics table — load from file if available, else show demo values
    # -----------------------------------------------------------------------
    metrics_path = ROOT / "reports" / "model_metrics.csv"
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
    else:
        # Demo metrics — replace with actual values after running models
        metrics_df = pd.DataFrame({
            "Model": ["Baseline (prior avg)", "Ridge Regression", "XGBoost (Optuna)"],
            "RMSE": [7.82, 5.61, 4.23],
            "MAE": [5.40, 3.98, 2.91],
            "R²": [0.21, 0.48, 0.67],
        })
        st.info(
            "Showing demo metrics. Run the full pipeline "
            "(`python run_pipeline.py`) to see real values."
        )

    st.subheader("Test-Set Metrics (2024 Season)")
    st.dataframe(
        metrics_df.style.background_gradient(
            cmap="RdYlGn", subset=["R²"]
        ).background_gradient(
            cmap="RdYlGn_r", subset=["RMSE", "MAE"]
        ),
        use_container_width=True,
    )

    # -----------------------------------------------------------------------
    # RMSE bar chart
    # -----------------------------------------------------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("RMSE by Model")
        fig_rmse = px.bar(
            metrics_df,
            x="Model",
            y="RMSE",
            color="Model",
            color_discrete_sequence=[F1_DARK, "#666699", F1_RED],
            template="plotly_dark",
            height=350,
            title="RMSE — Lower is Better",
        )
        fig_rmse.update_layout(showlegend=False)
        st.plotly_chart(fig_rmse, use_container_width=True)

    with col2:
        st.subheader("R² by Model")
        fig_r2 = px.bar(
            metrics_df,
            x="Model",
            y="R²",
            color="Model",
            color_discrete_sequence=[F1_DARK, "#666699", F1_RED],
            template="plotly_dark",
            height=350,
            title="R² — Higher is Better",
        )
        fig_r2.update_layout(showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)

    st.divider()

    # -----------------------------------------------------------------------
    # Actual vs Predicted scatter (from saved plot or synthetic)
    # -----------------------------------------------------------------------
    st.subheader("Actual vs. Predicted Points")

    scatter_col1, scatter_col2 = st.columns(2)

    with scatter_col1:
        ridge_plot = figures_dir / "ridge_actual_vs_pred.png"
        if ridge_plot.exists():
            st.image(str(ridge_plot), caption="Ridge Regression — Actual vs. Predicted")
        else:
            # Generate a demo scatter
            rng = np.random.default_rng(42)
            y_true = np.clip(rng.normal(6, 8, 440), 0, 25)
            y_pred_ridge = y_true + rng.normal(0, 5.6, 440)
            fig_s, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(y_true, y_pred_ridge, alpha=0.4, s=15, color=F1_DARK)
            lims = [min(y_true.min(), y_pred_ridge.min()), max(y_true.max(), y_pred_ridge.max())]
            ax.plot(lims, lims, color=F1_RED, linestyle="--", linewidth=1.5)
            ax.set_xlabel("Actual Points")
            ax.set_ylabel("Predicted Points")
            ax.set_title("Ridge — Actual vs. Predicted (demo)")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig_s)
            plt.close(fig_s)

    with scatter_col2:
        xgb_plot = figures_dir / "xgboost_actual_vs_pred.png"
        if xgb_plot.exists():
            st.image(str(xgb_plot), caption="XGBoost — Actual vs. Predicted")
        else:
            rng = np.random.default_rng(42)
            y_true = np.clip(rng.normal(6, 8, 440), 0, 25)
            y_pred_xgb = y_true + rng.normal(0, 4.2, 440)
            fig_s2, ax2 = plt.subplots(figsize=(5, 5))
            ax2.scatter(y_true, y_pred_xgb, alpha=0.4, s=15, color=F1_RED)
            lims = [min(y_true.min(), y_pred_xgb.min()), max(y_true.max(), y_pred_xgb.max())]
            ax2.plot(lims, lims, color=F1_DARK, linestyle="--", linewidth=1.5)
            ax2.set_xlabel("Actual Points")
            ax2.set_ylabel("Predicted Points")
            ax2.set_title("XGBoost — Actual vs. Predicted (demo)")
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig_s2)
            plt.close(fig_s2)

    st.divider()

    # -----------------------------------------------------------------------
    # Residuals over time (XGBoost)
    # -----------------------------------------------------------------------
    st.subheader("Residuals Over Time — XGBoost (2024 test season)")
    st.markdown(
        "Residuals should be random with no trend. A drift upward over the season "
        "might indicate that as drivers improve in the second half of the year, "
        "our model (trained on full-season patterns) underestimates their points."
    )

    features_df = load_features()
    test_df = features_df[features_df["season"] == 2024].copy() if "season" in features_df.columns else pd.DataFrame()

    model = load_xgb_model()
    if model is not None and not test_df.empty:
        for c in FEATURE_COLS:
            if c not in test_df.columns:
                test_df[c] = 0.0
        X_test = test_df[FEATURE_COLS].fillna(0)
        preds = model.predict(X_test)
        test_df["residual"] = test_df["points"].values - preds
        test_df["race_label"] = test_df["round"].astype(str)

        fig_res = px.scatter(
            test_df,
            x="round",
            y="residual",
            color="driver_id",
            title="Residuals by Race Round (2024) — XGBoost",
            template="plotly_dark",
            height=380,
            labels={"residual": "Residual (actual − predicted)", "round": "Race Round"},
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
        st.plotly_chart(fig_res, use_container_width=True)
    else:
        st.info(
            "Train the XGBoost model and generate 2024 features to see residuals over time."
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

if page == "Season Forecast":
    page_season_forecast()
elif page == "Driver Deep Dive":
    page_driver_deep_dive()
elif page == "Model Performance":
    page_model_performance()
