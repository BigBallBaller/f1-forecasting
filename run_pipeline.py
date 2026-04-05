"""
run_pipeline.py
===============
End-to-end pipeline runner for the F1 Championship Forecasting System.

Executes all stages in order and prints a final model comparison table.

Usage:
    python run_pipeline.py              # full pipeline
    python run_pipeline.py --skip-data  # skip data pull (use cached CSVs)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _banner(title: str) -> None:
    width = 65
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")


def stage_pull_fastf1() -> None:
    _banner("Stage 1: Pulling FastF1 data (2023–2024)")
    from data.pull_fastf1 import run
    run()


def stage_pull_ergast() -> None:
    _banner("Stage 2: Pulling Ergast data (2018–2024)")
    from data.pull_ergast import run
    run()


def stage_feature_engineering() -> pd.DataFrame:
    _banner("Stage 3: Feature Engineering")
    from features.feature_engineering import build_features
    df = build_features()
    print(f"[Features] Shape: {df.shape}")
    return df


def stage_baseline() -> dict[str, float]:
    _banner("Stage 4: Baseline Model")
    from models.baseline_model import run_baseline_pipeline
    metrics = run_baseline_pipeline()
    return metrics.get("naive", {"rmse": 0.0, "mae": 0.0, "r2": 0.0})


def stage_regression() -> dict[str, float]:
    _banner("Stage 5: Ridge + Lasso Regression")
    from models.regression_model import run_regression_pipeline
    metrics = run_regression_pipeline()
    return metrics.get("ridge", {"rmse": 0.0, "mae": 0.0, "r2": 0.0})


def stage_xgboost(
    baseline_metrics: dict[str, float],
    ridge_metrics: dict[str, float],
    n_trials: int = 50,
) -> dict[str, float]:
    _banner("Stage 6: XGBoost (Optuna Tuning)")
    from models.gradient_boost_model import run_xgboost_pipeline
    result = run_xgboost_pipeline(
        n_trials=n_trials,
        baseline_metrics=baseline_metrics,
        ridge_metrics=ridge_metrics,
    )
    return result.get("test_metrics", {"rmse": 0.0, "mae": 0.0, "r2": 0.0})


def stage_forecast() -> None:
    _banner("Stage 7: 2025 Season Forecast (Monte Carlo)")
    from forecast.season_forecast import run_season_forecast
    run_season_forecast(
        model_path="models/saved/xgboost_model.pkl",
        feature_path="data/processed/features_2025.csv",
        n_simulations=1_000,
        save_path="forecast/2025_season_forecast.csv",
    )


def save_metrics_csv(
    baseline: dict[str, float],
    ridge: dict[str, float],
    xgb: dict[str, float],
) -> None:
    """Save a model comparison CSV for the Streamlit dashboard."""
    Path("reports").mkdir(exist_ok=True)
    df = pd.DataFrame({
        "Model": ["Baseline (prior avg)", "Ridge Regression", "XGBoost (Optuna)"],
        "RMSE": [baseline["rmse"], ridge["rmse"], xgb["rmse"]],
        "MAE": [baseline["mae"], ridge["mae"], xgb["mae"]],
        "R²": [baseline["r2"], ridge["r2"], xgb["r2"]],
    })
    df.to_csv("reports/model_metrics.csv", index=False)
    print("[Save] Model metrics → reports/model_metrics.csv")


def print_final_comparison(
    baseline: dict[str, float],
    ridge: dict[str, float],
    xgb: dict[str, float],
) -> None:
    """Print the final formatted model comparison table."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("  FINAL MODEL COMPARISON — F1 Points Prediction (2024 Test)")
    print(sep)
    print(f"  {'Model':<26} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*54}")
    rows = [
        ("Baseline (prior avg)", baseline),
        ("Ridge Regression", ridge),
        ("XGBoost (Optuna)", xgb),
    ]
    for name, m in rows:
        print(f"  {name:<26} {m['rmse']:>8.4f} {m['mae']:>8.4f} {m['r2']:>8.4f}")
    print(sep)
    if baseline["rmse"] > 0 and xgb["rmse"] > 0:
        rmse_lift = (baseline["rmse"] - xgb["rmse"]) / baseline["rmse"] * 100
        print(f"  XGBoost vs. Baseline: {rmse_lift:.1f}% RMSE reduction")
    print(sep + "\n")


def main(skip_data: bool = False, n_trials: int = 50) -> None:
    t0 = time.time()

    # Create output directories
    for d in ["data/processed", "data/cache/fastf1", "models/saved",
              "forecast", "reports/figures"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    if not skip_data:
        stage_pull_fastf1()
        stage_pull_ergast()
    else:
        print("[Skip] Data pull stages skipped (--skip-data flag).")

    stage_feature_engineering()
    baseline_metrics = stage_baseline()
    ridge_metrics = stage_regression()
    xgb_metrics = stage_xgboost(baseline_metrics, ridge_metrics, n_trials=n_trials)
    stage_forecast()

    save_metrics_csv(baseline_metrics, ridge_metrics, xgb_metrics)
    print_final_comparison(baseline_metrics, ridge_metrics, xgb_metrics)

    elapsed = time.time() - t0
    print(f"[Pipeline] Complete in {elapsed/60:.1f} minutes.")
    print("\nTo launch the dashboard:")
    print("  streamlit run viz/dashboard.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F1 Forecasting Pipeline")
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip FastF1 and Ergast data pulls (use existing processed CSVs).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Number of Optuna hyperparameter trials (default: 50).",
    )
    args = parser.parse_args()
    main(skip_data=args.skip_data, n_trials=args.trials)
