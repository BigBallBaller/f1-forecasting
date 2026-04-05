"""
regression_model.py
===================
Ridge and Lasso regression with proper temporal cross-validation and SHAP explanations.

WHY REGULARIZATION IS ESSENTIAL FOR F1 FEATURES
-----------------------------------------------------------------------
F1 features are highly multicollinear. Consider:
  - points_momentum and rolling_avg_points_last3 both capture recent form.
  - quali_position_avg and grid_to_finish_avg both encode starting position.
  - dnf_rate_rolling and constructor_reliability_score both measure reliability.

In standard OLS, multicollinearity inflates coefficient variance — the model
"can't decide" how to allocate credit between correlated features, producing
wildly unstable coefficients that overfit to training noise.

Ridge (L2) penalizes large coefficients by adding λΣβ² to the loss.
This shrinks correlated coefficients toward each other rather than
assigning arbitrary large/small values to each member of a correlated group.

Lasso (L1) penalizes via λΣ|β|, which drives some coefficients exactly to zero —
performing automatic feature selection. When you have more features than you
trust, Lasso acts as a built-in variable selector.

For F1: Ridge is usually better because we believe all features matter somewhat.
Lasso is useful for identifying which features are truly redundant.

## INTERVIEW TALKING POINT:
-----------------------------------------------------------------------
1. RIDGE vs LASSO vs ELASTICNET — WHEN TO USE WHICH
   Ridge: Many features, all plausibly relevant, moderate multicollinearity.
          Shrinks all coefficients, keeps all features. Good for F1.
   Lasso: Suspect many features are noise. Want a sparse model. Can
          struggle when features are correlated (arbitrarily zeros one).
   ElasticNet: Compromise — L1 for sparsity, L2 for correlation handling.

2. WHY TimeSeriesSplit INSTEAD OF KFold
   KFold randomly shuffles the data before splitting into folds. This means
   fold 1's validation set might contain races from 2019 even though fold 1's
   training set contains 2022 races. The model "sees the future" during CV —
   validation metrics will be artificially optimistic. TimeSeriesSplit respects
   temporal ordering: fold k trains on the first k portions, validates on the
   (k+1)th. This mimics real deployment where you always train on the past and
   predict the future.

3. SHAP (SHapley Additive exPlanations)
   Traditional feature importance (permutation, Gini) tells you which features
   the model uses. SHAP tells you for THIS SPECIFIC PREDICTION, how much did
   each feature push the prediction up or down, and in which direction?
   This is the difference between "dnf_rate is important globally" vs.
   "for Verstappen at Bahrain, high reliability added +3 predicted points."
   SHAP values sum exactly to the difference between the prediction and
   the global mean prediction — they're grounded in game theory (Shapley values).
-----------------------------------------------------------------------
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FEATURE_PATH = "data/processed/features.csv"
MODEL_SAVE_PATH = "models/saved/ridge_model.pkl"
PLOT_DIR = "reports/figures"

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
    """Load the feature matrix and return temporal train/test splits.

    Returns:
        (X_train, y_train, X_test, y_test) as DataFrames/Series.
    """
    if not Path(FEATURE_PATH).exists():
        raise FileNotFoundError(
            f"Feature file not found: '{FEATURE_PATH}'. "
            "Run features/feature_engineering.py first."
        )

    df = pd.read_csv(FEATURE_PATH)
    available = [c for c in FEATURE_COLS if c in df.columns]

    if len(available) < len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(available)
        print(f"[WARN] Features missing (using NaN): {missing}")
        for c in missing:
            df[c] = 0.0

    train_mask = df["season"].isin(TRAIN_YEARS)
    test_mask = df["season"].isin(TEST_YEARS)

    # WHY fillna(0): impute missing features with zero rather than dropping rows.
    # Dropping rows removes entire races from the training set, which can
    # introduce bias if missing data correlates with performance (e.g. DNFs
    # often have no sector time data).
    X_train = df.loc[train_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
    y_train = df.loc[train_mask, TARGET].reset_index(drop=True)
    X_test = df.loc[test_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
    y_test = df.loc[test_mask, TARGET].reset_index(drop=True)

    if X_test.empty:
        print("[WARN] No 2024 test data; using 2023 as test set.")
        test_mask = df["season"] == 2023
        train_mask = df["season"].isin(TRAIN_YEARS[:-1])
        X_train = df.loc[train_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
        y_train = df.loc[train_mask, TARGET].reset_index(drop=True)
        X_test = df.loc[test_mask, FEATURE_COLS].fillna(0).reset_index(drop=True)
        y_test = df.loc[test_mask, TARGET].reset_index(drop=True)

    print(f"[Data] Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Cross-validated Ridge regression
# ---------------------------------------------------------------------------

def train_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alphas: list[float] | None = None,
) -> Pipeline:
    """Tune and fit a Ridge regression model using TimeSeriesSplit CV.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        alphas: Grid of regularization strengths to search over. If None,
                uses a log-spaced grid from 0.01 to 1000.

    Returns:
        Fitted sklearn Pipeline with StandardScaler → Ridge.

    Notes:
        WHY StandardScaler before Ridge: Ridge penalizes large coefficients.
        Without scaling, a feature with large numeric values (e.g. pit_stop_avg_ms
        in thousands) will appear to have a small coefficient even if it's
        actually important. Scaling puts all features on the same magnitude so
        the penalty is applied fairly.

        WHY TimeSeriesSplit(n_splits=5): See module docstring. In F1 with 6
        training seasons, 5 splits gives us roughly one-season-per-fold —
        the model trains on seasons 1-N and validates on season N+1, exactly
        mirroring how it will be deployed.
    """
    if alphas is None:
        # WHY log-spaced: ridge sensitivity to alpha is multiplicative, not additive.
        # 0.1 vs 1.0 is as meaningful as 10 vs 100.
        alphas = list(np.logspace(-2, 3, 20))

    tscv = TimeSeriesSplit(n_splits=5)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge()),
    ])

    param_grid = {"ridge__alpha": alphas}

    # WHY neg_root_mean_squared_error: sklearn uses "higher is better" convention,
    # so RMSE is negated. GridSearchCV will return the alpha that minimises RMSE.
    gs = GridSearchCV(
        pipe,
        param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)

    best_alpha = gs.best_params_["ridge__alpha"]
    best_cv_rmse = -gs.best_score_

    print(f"[Ridge] Best alpha: {best_alpha:.4f}  |  CV RMSE: {best_cv_rmse:.4f}")
    return gs.best_estimator_


# ---------------------------------------------------------------------------
# Cross-validated Lasso regression
# ---------------------------------------------------------------------------

def train_lasso(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alphas: list[float] | None = None,
) -> Pipeline:
    """Tune and fit a Lasso regression model using TimeSeriesSplit CV.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        alphas: Regularization strengths to search. Defaults to log-spaced grid.

    Returns:
        Fitted sklearn Pipeline with StandardScaler → Lasso.
    """
    if alphas is None:
        alphas = list(np.logspace(-3, 2, 20))

    tscv = TimeSeriesSplit(n_splits=5)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(max_iter=10000)),
    ])

    param_grid = {"lasso__alpha": alphas}

    gs = GridSearchCV(
        pipe,
        param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)

    best_alpha = gs.best_params_["lasso__alpha"]
    best_cv_rmse = -gs.best_score_

    # Report which features Lasso zeroed out
    lasso_coef = gs.best_estimator_.named_steps["lasso"].coef_
    zero_features = [FEATURE_COLS[i] for i, c in enumerate(lasso_coef) if c == 0]
    nonzero = len(FEATURE_COLS) - len(zero_features)

    print(f"[Lasso] Best alpha: {best_alpha:.4f}  |  CV RMSE: {best_cv_rmse:.4f}")
    print(f"[Lasso] Features retained: {nonzero}/{len(FEATURE_COLS)}")
    if zero_features:
        print(f"[Lasso] Zeroed features: {zero_features}")

    return gs.best_estimator_


# ---------------------------------------------------------------------------
# Feature importance plot
# ---------------------------------------------------------------------------

def plot_feature_importance(
    model: Pipeline,
    model_name: str = "Ridge",
    save_dir: str = PLOT_DIR,
) -> None:
    """Plot standardised regression coefficients as a horizontal bar chart.

    After scaling, coefficient magnitudes are directly comparable — the
    feature with the largest |coefficient| has the most influence on predictions.
    For Lasso, zero bars confirm automatic feature elimination.

    Args:
        model: Fitted sklearn Pipeline (must contain a scaler and linear model).
        model_name: Label for plot title and filename.
        save_dir: Directory to save the PNG.
    """
    # Extract the linear model from the pipeline
    linear_step = model.steps[-1][1]
    coefs = linear_step.coef_

    if len(coefs) != len(FEATURE_COLS):
        print("[WARN] Coefficient count mismatch — skipping importance plot.")
        return

    coef_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "coefficient": coefs,
    }).sort_values("coefficient", key=abs, ascending=True)

    colors = ["#e8002d" if c > 0 else "#1a1a2e" for c in coef_df["coefficient"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(coef_df["feature"], coef_df["coefficient"], color=colors, height=0.7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardised Coefficient (effect on predicted points)", fontsize=12)
    ax.set_title(f"{model_name} — Feature Coefficients\n(after StandardScaler; directly comparable)", fontsize=13, fontweight="bold")

    # Annotate values
    for bar, val in zip(bars, coef_df["coefficient"]):
        ax.text(
            val + (0.02 if val >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
        )

    ax.grid(True, alpha=0.3, axis="x")
    ax.set_facecolor("#f8f9fa")
    fig.tight_layout()

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(save_dir) / f"{model_name.lower()}_feature_importance.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Feature importance saved → {save_path}")


# ---------------------------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------------------------

def compute_shap_values(
    model: Pipeline,
    X_test: pd.DataFrame,
    model_name: str = "Ridge",
    save_dir: str = PLOT_DIR,
) -> np.ndarray:
    """Compute SHAP values for the linear model and save a summary plot.

    For linear models, SHAP values are computed analytically:
        SHAP_i = β_i × (x_i - E[x_i])
    This is equivalent to the LinearExplainer and runs instantly.

    Args:
        model: Fitted sklearn Pipeline with a linear model step.
        X_test: Test feature matrix.
        model_name: Label for plot filenames.
        save_dir: Directory to save plots.

    Returns:
        SHAP values array (n_samples × n_features).
    """
    # Scale X_test using the pipeline's scaler
    scaler = model.named_steps["scaler"]
    X_scaled = scaler.transform(X_test)
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS)

    linear_step = model.steps[-1][1]

    # WHY LinearExplainer: exact SHAP for linear models in O(n×p) time.
    # For tree models we'd use TreeExplainer; for neural nets, DeepExplainer.
    explainer = shap.LinearExplainer(linear_step, X_scaled_df, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_scaled_df)

    # Summary plot
    fig, _ = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X_scaled_df,
        feature_names=FEATURE_COLS,
        show=False,
        plot_type="dot",
        max_display=len(FEATURE_COLS),
    )
    plt.title(f"SHAP Feature Importance — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    shap_path = Path(save_dir) / f"{model_name.lower()}_shap_summary.png"
    plt.savefig(shap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] SHAP summary saved → {shap_path}")

    return shap_values


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict[str, float]:
    """Compute and print RMSE, MAE, R² metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    print(f"  [{label}] RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(model: Pipeline, path: str = MODEL_SAVE_PATH) -> None:
    """Serialise the fitted Ridge pipeline to disk.

    Args:
        model: Fitted sklearn Pipeline to save.
        path: Destination file path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Save] Model saved → {path}")


def load_model(path: str = MODEL_SAVE_PATH) -> Pipeline:
    """Load a previously saved model from disk.

    Args:
        path: Path to the pickle file.

    Returns:
        Deserialised sklearn Pipeline.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Actual vs. Predicted scatter plot
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_dir: str = PLOT_DIR,
) -> None:
    """Plot actual vs. predicted points with a perfect-prediction diagonal.

    Args:
        y_true: Ground-truth points values.
        y_pred: Model predictions.
        model_name: Label for plot title and filename.
        save_dir: Directory to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.4, s=25, color="#1a1a2e", label="Predictions")

    lims = [min(y_true.min(), y_pred.min()) - 1, max(y_true.max(), y_pred.max()) + 1]
    ax.plot(lims, lims, color="#e8002d", linewidth=1.5, linestyle="--", label="Perfect prediction")

    ax.set_xlabel("Actual Points", fontsize=12)
    ax.set_ylabel("Predicted Points", fontsize=12)
    ax.set_title(f"{model_name} — Actual vs. Predicted Points", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / f"{model_name.lower().replace(' ', '_')}_actual_vs_pred.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Actual vs. predicted saved → {path}")


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_regression_pipeline() -> dict[str, dict[str, float]]:
    """Orchestrate the full Ridge + Lasso modelling pipeline.

    Steps:
        1. Load and split data.
        2. Train Ridge with TimeSeriesSplit CV.
        3. Train Lasso with TimeSeriesSplit CV.
        4. Evaluate both on held-out test set.
        5. Generate feature importance and SHAP plots.
        6. Save Ridge model to disk.

    Returns:
        Dictionary with 'ridge' and 'lasso' metric dicts.
    """
    print("=" * 60)
    print("  Regularized Regression Pipeline (Ridge + Lasso)")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_data()

    # Ridge
    print("\n[Ridge] Training with TimeSeriesSplit CV ...")
    ridge_model = train_ridge(X_train, y_train)
    ridge_pred = ridge_model.predict(X_test)
    ridge_metrics = compute_metrics(y_test.values, ridge_pred, "Ridge")

    # Lasso
    print("\n[Lasso] Training with TimeSeriesSplit CV ...")
    lasso_model = train_lasso(X_train, y_train)
    lasso_pred = lasso_model.predict(X_test)
    lasso_metrics = compute_metrics(y_test.values, lasso_pred, "Lasso")

    # Plots
    plot_feature_importance(ridge_model, "Ridge")
    plot_feature_importance(lasso_model, "Lasso")
    plot_actual_vs_predicted(y_test.values, ridge_pred, "Ridge")
    plot_actual_vs_predicted(y_test.values, lasso_pred, "Lasso")
    compute_shap_values(ridge_model, X_test, "Ridge")

    # Save Ridge
    save_model(ridge_model)

    print("\n[Regression Pipeline] Complete.")
    return {"ridge": ridge_metrics, "lasso": lasso_metrics}


if __name__ == "__main__":
    metrics = run_regression_pipeline()
