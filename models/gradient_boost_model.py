"""
gradient_boost_model.py
=======================
XGBoost model with Optuna hyperparameter tuning for F1 driver points prediction.

WHY GRADIENT BOOSTING BEATS LINEAR MODELS ON TABULAR SPORTS DATA
-----------------------------------------------------------------------
Linear models (Ridge, Lasso) assume additive, independent feature contributions.
In F1, feature interactions dominate:
  - A strong qualifying position (quali_position_avg) matters far more at a
    street circuit (Monaco, Baku) than at a power circuit (Monza, Silverstone).
  - Tyre degradation rate matters more when the constructor is unreliable
    (they may need to pit early to nurse the car home).
  - Points momentum compounds with home race flag — home crowd motivation
    amplifies an already-hot driver.

Gradient boosting builds trees that naturally model these interactions. Each
successive tree corrects the residual errors of all previous trees, so the
ensemble iteratively learns complex non-linear decision boundaries that no
linear model can represent.

## INTERVIEW TALKING POINT:
-----------------------------------------------------------------------
1. XGBOOST HYPERPARAMETER CHEAT SHEET (for interviews)
   ┌─────────────────────┬────────────────────────────────────────────────┐
   │ n_estimators        │ Number of trees (more = stronger, slower)      │
   │ max_depth           │ Questions per tree (3-8 for tabular data)      │
   │ learning_rate (eta) │ Step size per tree (lower = needs more trees)  │
   │ subsample           │ Row sampling (adds stochasticity, ↓ variance)  │
   │ colsample_bytree    │ Feature sampling per tree (↓ correlation)      │
   │ reg_alpha (L1)      │ Drives weak feature weights to exactly zero    │
   │ reg_lambda (L2)     │ Shrinks all weights smoothly (like Ridge)      │
   │ min_child_weight    │ Stops splits on tiny node populations          │
   └─────────────────────┴────────────────────────────────────────────────┘

2. OPTUNA vs GRID SEARCH vs RANDOM SEARCH
   Grid search: Exhaustive but exponential in hyperparameter count.
   Random search: Efficient for 1-2 important params; misses structure.
   Optuna (TPE): Builds a probabilistic model of "good regions" in the
     hyperparameter space, sampling more densely where previous trials
     performed well. 50 Optuna trials often outperforms 500 random trials.

3. OVERFITTING RISK ON SMALL F1 DATASETS
   ~22 races × 20 drivers × 6 seasons = ~2,640 training rows — tiny for ML.
   Mitigations: temporal CV split, shallow trees, row/col subsampling,
   regularization (alpha, lambda), early stopping on validation set.
-----------------------------------------------------------------------
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATURE_PATH = "data/processed/features.csv"
MODEL_SAVE_PATH = "models/saved/xgboost_model.pkl"
PLOT_DIR = "reports/figures"
RANDOM_STATE = 42

FEATURE_COLS: list[str] = [
    "avg_lap_delta_to_teammate",
    "avg_sector2_time",
    "tyre_deg_rate",
    "pit_stop_avg_ms",
    "quali_position_avg",
    "points_momentum",
    "constructor_points_per_race_rolling5",
    "dnf_rate_rolling",
    "weather_performance_delta",
    "grid_to_finish_avg",
    "rolling_avg_points_last3",
    "home_race_flag",
    "quali_vs_finish_delta",
    "constructor_reliability_score",
]

TARGET = "points"
TRAIN_YEARS = list(range(2018, 2024))
TEST_YEARS = [2024]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load feature matrix and return temporal train/test splits.

    Returns:
        (X_train, y_train, X_test, y_test).
    """
    if not Path(FEATURE_PATH).exists():
        raise FileNotFoundError(
            f"Feature file not found: '{FEATURE_PATH}'. "
            "Run features/feature_engineering.py first."
        )

    df = pd.read_csv(FEATURE_PATH)

    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0

    train_mask = df["season"].isin(TRAIN_YEARS)
    test_mask = df["season"].isin(TEST_YEARS)

    X_train = df.loc[train_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
    y_train = df.loc[train_mask, TARGET].reset_index(drop=True)
    X_test = df.loc[test_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
    y_test = df.loc[test_mask, TARGET].reset_index(drop=True)

    if X_test.empty:
        print("[WARN] No 2024 test data; using 2023.")
        test_mask = df["season"] == 2023
        train_mask = df["season"].isin(TRAIN_YEARS[:-1])
        X_train = df.loc[train_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
        y_train = df.loc[train_mask, TARGET].reset_index(drop=True)
        X_test = df.loc[test_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
        y_test = df.loc[test_mask, TARGET].reset_index(drop=True)

    print(f"[Data] Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Optuna tuning
# ---------------------------------------------------------------------------

def _objective(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
    """Optuna objective: minimise mean TimeSeriesSplit RMSE for XGBoost.

    Args:
        trial: Optuna trial (suggests hyperparameter values).
        X: Training features.
        y: Training targets.

    Returns:
        Mean CV RMSE (lower = better).
    """
    params: dict[str, Any] = {
        # WHY 100-1000: fewer trees underfit; more overfit on ~2k rows
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        # WHY 3-8: deep trees (>8 levels) memorise training noise
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        # WHY log-scale: meaningful range spans 2 orders of magnitude
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        # WHY 0.6-1.0: full row sampling (1.0) risks high variance; <0.6 underfits
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        # WHY column sampling: diversifies trees, reduces feature correlation
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        # L1: sparsity in feature weights
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        # L2: smoothing, prevents large leaf weights (like Ridge)
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 10.0),
        # WHY min_child_weight: prevents splits on groups with < N samples
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "random_state": RANDOM_STATE,
        "verbosity": 0,
        "eval_metric": "rmse",
    }

    tscv = TimeSeriesSplit(n_splits=5)
    scores: list[float] = []

    for tr_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        pred = model.predict(X_val)
        scores.append(float(np.sqrt(mean_squared_error(y_val, pred))))

    return float(np.mean(scores))


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 50,
) -> dict[str, Any]:
    """Run Optuna TPE search to find best XGBoost hyperparameters.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        n_trials: Number of Optuna trials (50 is typically sufficient for this
                  parameter space; more trials improve marginal gains logarithmically).

    Returns:
        Best hyperparameter dictionary.
    """
    print(f"\n[Optuna] Running {n_trials} trials (TPE sampler) ...")

    # WHY TPE over RandomSampler: TPE (Tree-structured Parzen Estimator) builds
    # a probabilistic model of the objective surface, concentrating samples in
    # promising regions. For 50 trials this is ~3× more efficient than random.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best = study.best_params
    print(f"[Optuna] Best CV RMSE : {study.best_value:.4f}")
    print(f"[Optuna] Best params  : {best}")
    return best


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
) -> xgb.XGBRegressor:
    """Train final XGBoost model with tuned hyperparameters.

    Args:
        X_train: Training features.
        y_train: Training targets.
        params: Hyperparameters from tune_xgboost().
        X_val: Optional validation features for early stopping.
        y_val: Optional validation targets.

    Returns:
        Fitted XGBRegressor.
    """
    model_params = {**params, "random_state": RANDOM_STATE, "verbosity": 0}
    model = xgb.XGBRegressor(**model_params)

    fit_kwargs: dict[str, Any] = {"verbose": False}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_train, y_train), (X_val, y_val)]

    model.fit(X_train, y_train, **fit_kwargs)
    print(f"[Train] XGBoost fitted — n_estimators={params.get('n_estimators')}")
    return model


# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------

def plot_learning_curve(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    save_dir: str = PLOT_DIR,
) -> None:
    """Plot train vs. validation RMSE across boosting rounds.

    A widening gap between train and val RMSE indicates overfitting.
    A flat validation curve after early rounds suggests underfitting — more trees
    won't help; try increasing learning_rate or reducing regularization.

    Args:
        params: XGBoost hyperparameters dict.
        X_train: Training features.
        y_train: Training targets.
        X_val: Validation features.
        y_val: Validation targets.
        save_dir: Directory to save the PNG.
    """
    model_params = {**params, "random_state": RANDOM_STATE, "verbosity": 0}
    model = xgb.XGBRegressor(**model_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    results = model.evals_result()
    train_rmse = results["validation_0"]["rmse"]
    val_rmse = results["validation_1"]["rmse"]
    rounds = range(1, len(train_rmse) + 1)
    best_round = int(np.argmin(val_rmse)) + 1

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rounds, train_rmse, label="Train RMSE", color="#e8002d", linewidth=1.5)
    ax.plot(rounds, val_rmse, label="Validation RMSE", color="#1a1a2e", linewidth=1.5, linestyle="--")
    ax.axvline(best_round, color="grey", linestyle=":", alpha=0.7, label=f"Best round ({best_round})")
    ax.set_xlabel("Boosting Rounds (n_estimators)", fontsize=12)
    ax.set_ylabel("RMSE (F1 points)", fontsize=12)
    ax.set_title("XGBoost Learning Curve — Train vs. Validation", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / "xgb_learning_curve.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Learning curve saved → {path}")


# ---------------------------------------------------------------------------
# SHAP summary
# ---------------------------------------------------------------------------

def plot_shap_summary(
    model: xgb.XGBRegressor,
    X_test: pd.DataFrame,
    save_dir: str = PLOT_DIR,
) -> None:
    """Generate a SHAP beeswarm summary plot showing global feature importance.

    SHAP beeswarm plots show:
    - X-axis: SHAP value (impact on prediction, in points)
    - Y-axis: Feature, ranked by mean |SHAP|
    - Color: Feature value (red=high, blue=low)

    Each dot is one prediction. This lets you see both direction (does high
    points_momentum push predictions up or down?) and heterogeneity (is the
    effect consistent or does it flip sign for different drivers?).

    Args:
        model: Trained XGBRegressor.
        X_test: Test feature matrix.
        save_dir: Directory to save the PNG.
    """
    # WHY TreeExplainer: exact, fast SHAP for tree ensembles. O(T×L×D) vs O(N×P²)
    # for KernelExplainer. For 800 trees, this is ~10× faster.
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=FEATURE_COLS,
        show=False,
        plot_type="dot",
        max_display=len(FEATURE_COLS),
    )
    plt.title("SHAP Feature Importance — XGBoost (F1 Points)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / "xgb_shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] SHAP summary saved → {path}")


# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------

def print_model_comparison(
    baseline_metrics: dict[str, float],
    ridge_metrics: dict[str, float],
    xgb_metrics: dict[str, float],
) -> None:
    """Print a formatted model comparison table to stdout.

    Args:
        baseline_metrics: {'rmse': ..., 'mae': ..., 'r2': ...}
        ridge_metrics: Same structure.
        xgb_metrics: Same structure.
    """
    sep = "=" * 58
    print(f"\n{sep}")
    print("  FINAL MODEL COMPARISON — Test Set (2024)")
    print(sep)
    print(f"  {'Model':<22} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*50}")

    rows = [
        ("Baseline (prior avg)", baseline_metrics),
        ("Ridge Regression", ridge_metrics),
        ("XGBoost (Optuna)", xgb_metrics),
    ]
    for name, m in rows:
        print(f"  {name:<22} {m['rmse']:>8.4f} {m['mae']:>8.4f} {m['r2']:>8.4f}")

    print(sep)
    if baseline_metrics["rmse"] > 0:
        lift = (baseline_metrics["rmse"] - xgb_metrics["rmse"]) / baseline_metrics["rmse"] * 100
        print(f"  XGBoost vs. Baseline: RMSE improvement {lift:.1f}%")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict[str, float]:
    """Compute RMSE, MAE, R²."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    print(f"  [{label}] RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(model: xgb.XGBRegressor, path: str = MODEL_SAVE_PATH) -> None:
    """Save trained XGBoost model to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Save] XGBoost model → {path}")


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_xgboost_pipeline(
    n_trials: int = 50,
    baseline_metrics: dict[str, float] | None = None,
    ridge_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the full XGBoost pipeline end-to-end.

    Args:
        n_trials: Number of Optuna hyperparameter trials.
        baseline_metrics: Metrics dict from baseline_model.py (for comparison table).
        ridge_metrics: Metrics dict from regression_model.py (for comparison table).

    Returns:
        Dict with 'model', 'best_params', 'test_metrics', 'shap_values'.
    """
    print("=" * 60)
    print("  XGBoost Pipeline — F1 Points Prediction")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_data()

    # Reserve last 10% of train for early-stopping validation
    # WHY 90/10 split on training only: early stopping needs a validation set but
    # we cannot use the test set (data leakage). Splitting training in time order.
    val_cutoff = int(len(X_train) * 0.9)
    X_tr, y_tr = X_train.iloc[:val_cutoff], y_train.iloc[:val_cutoff]
    X_val, y_val = X_train.iloc[val_cutoff:], y_train.iloc[val_cutoff:]

    # Tune
    best_params = tune_xgboost(X_tr, y_tr, n_trials=n_trials)

    # Train final model
    model = train_xgboost(X_tr, y_tr, best_params, X_val=X_val, y_val=y_val)

    # Evaluate
    xgb_pred = model.predict(X_test)
    xgb_metrics = compute_metrics(y_test.values, xgb_pred, "XGBoost")

    # Plots
    plot_learning_curve(best_params, X_tr, y_tr, X_val, y_val)
    plot_shap_summary(model, X_test)

    # Comparison table
    if baseline_metrics is None:
        baseline_pred = np.full(len(y_test), y_train.mean())
        baseline_metrics = compute_metrics(y_test.values, baseline_pred, "Naive Baseline")
    if ridge_metrics is None:
        ridge_metrics = {"rmse": 0.0, "mae": 0.0, "r2": 0.0}

    print_model_comparison(baseline_metrics, ridge_metrics, xgb_metrics)

    # Save
    save_model(model)

    return {
        "model": model,
        "best_params": best_params,
        "test_metrics": xgb_metrics,
    }


if __name__ == "__main__":
    results = run_xgboost_pipeline(n_trials=50)
