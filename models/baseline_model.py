"""
baseline_model.py
=================
Establish a naive performance baseline before reaching for complex models.

The baseline answers: "What's the simplest possible prediction, and how well
does it do?" If our fancy ML model can't beat this, something is wrong.

Baseline strategy: predict each driver's points in the next race using their
previous season's average points per race. This encodes the reasonable prior
that "good drivers tend to stay good" — but it's blind to car changes, form
streaks, injuries, and rule regulation shifts.

Why OLS (Ordinary Least Squares) here?
    OLS makes no assumptions about multicollinearity between features and
    applies no regularization. It's the 'full-trust' model — it takes the
    data at face value. We use it here to expose what raw linear relationships
    look like before we apply Ridge/Lasso regularization.

## INTERVIEW TALKING POINT:
-----------------------------------------------------------------------
1. WHY START WITH A BASELINE?
   A model that achieves RMSE = 4.2 sounds impressive in isolation. But
   if simply predicting last season's average gives RMSE = 4.0, the
   complex model adds negative value after accounting for implementation
   cost and interpretability loss. Always benchmark against the simplest
   credible predictor.

2. WHAT OLS REGRESSION TELLS US ABOUT F1 DATA
   The OLS summary (statsmodels) prints p-values, confidence intervals,
   R², and the Durbin-Watson statistic. In temporal sports data, we
   almost always see autocorrelated residuals (Durbin-Watson ≠ 2.0)
   because one race's outcome influences the next (tyre allocation,
   grid drops, points pressure). That autocorrelation is a signal that
   we need time-aware models (TimeSeriesSplit, lag features).

3. RESIDUAL DIAGNOSTICS — WHY EACH ONE MATTERS
   QQ plot: Tests normality. OLS assumes Gaussian errors. Fat tails in
     F1 points (caused by crashes, retirements, rain) violate this.
   Residuals vs. Fitted: Detects heteroscedasticity — when error
     variance grows with predicted points (common in sports: top
     drivers have more variable outcomes than back-markers).
   Scale-Location: Another heteroscedasticity check with a clearer
     visual pattern.
-----------------------------------------------------------------------
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

FEATURE_PATH = "data/processed/features.csv"
PLOT_DIR = "reports/figures"
TARGET = "points"
TRAIN_YEARS = list(range(2018, 2024))
TEST_YEARS = [2024]


# ---------------------------------------------------------------------------
# Naive baseline predictor
# ---------------------------------------------------------------------------

def compute_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Predict each driver's next-race points using their prior-season average.

    Args:
        df: Feature DataFrame with columns [driver_id, season, round, points].

    Returns:
        DataFrame with a 'naive_prediction' column added.

    Notes:
        WHY prior season (not rolling): A season average anchors to the whole
        year of car performance. Using a rolling within-season average would
        incorporate information from the current season's races — fine for some
        uses, but this baseline intentionally uses only pre-season information.
    """
    prior_season_avg = (
        df.groupby(["driver_id", "season"])[TARGET]
        .mean()
        .reset_index()
        .rename(columns={TARGET: "prior_season_avg_points", "season": "prior_season"})
    )
    prior_season_avg["season"] = prior_season_avg["prior_season"] + 1  # shift forward

    df = df.merge(
        prior_season_avg[["driver_id", "season", "prior_season_avg_points"]],
        on=["driver_id", "season"],
        how="left",
    )
    # For drivers with no prior season (rookies), use the overall mean
    overall_mean = df[TARGET].mean()
    df["naive_prediction"] = df["prior_season_avg_points"].fillna(overall_mean)
    return df


# ---------------------------------------------------------------------------
# OLS regression
# ---------------------------------------------------------------------------

def run_ols(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: list[str],
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fit an OLS regression model and print the statsmodels summary.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        feature_names: Names of the feature columns.

    Returns:
        Fitted statsmodels OLS results object.

    Notes:
        WHY add_constant: OLS needs an intercept term (β₀). Without it,
        the regression line is forced through the origin — almost never
        appropriate for points prediction (a driver on a bad day still
        scores 0, not negative, so the intercept is meaningful).
    """
    X_with_const = sm.add_constant(X_train.rename(columns=str))
    model = sm.OLS(y_train, X_with_const).fit()
    print("\n" + "=" * 70)
    print("  OLS REGRESSION SUMMARY")
    print("=" * 70)
    print(model.summary())
    return model


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------

def plot_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "OLS",
    save_dir: str = PLOT_DIR,
) -> None:
    """Generate a 2×2 panel of residual diagnostic plots.

    Panel layout:
        [0,0] Residuals vs. Fitted   — checks linearity and heteroscedasticity
        [0,1] QQ Plot                — checks normality of residuals
        [1,0] Scale-Location         — second heteroscedasticity check
        [1,1] Histogram of residuals — visual normality check

    Args:
        y_true: Actual target values.
        y_pred: Model predictions.
        model_name: String label for plot titles.
        save_dir: Directory to save the PNG.
    """
    residuals = y_true - y_pred
    std_residuals = residuals / (residuals.std() + 1e-9)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        f"{model_name} — Residual Diagnostics", fontsize=14, fontweight="bold"
    )

    # --- [0,0] Residuals vs. Fitted ---
    # WHAT: Plots raw residuals against predicted values.
    # VIOLATION: A funnel shape (variance grows with fitted value) = heteroscedasticity.
    #            A curve = non-linearity that a linear model is missing.
    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.4, s=20, color="#1a1a2e")
    ax.axhline(0, color="#e8002d", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Fitted Values (predicted points)")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs. Fitted\n(ideal: random scatter around 0)")
    ax.grid(True, alpha=0.3)

    # --- [0,1] QQ Plot ---
    # WHAT: Compares residual quantiles against a theoretical normal distribution.
    # VIOLATION: Tails diverging from the diagonal = non-Gaussian errors.
    #            In F1, crashes/DNFs create fat tails — expect some divergence.
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax.scatter(osm, osr, alpha=0.5, s=15, color="#1a1a2e")
    line_x = np.array([min(osm), max(osm)])
    ax.plot(line_x, slope * line_x + intercept, color="#e8002d", linewidth=1.5)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.set_title("Normal Q-Q Plot\n(ideal: points on the diagonal)")
    ax.grid(True, alpha=0.3)

    # --- [1,0] Scale-Location (sqrt of |std residuals| vs. fitted) ---
    # WHAT: A cleaner view of heteroscedasticity.
    # VIOLATION: Upward slope = error variance grows with prediction magnitude.
    ax = axes[1, 0]
    ax.scatter(y_pred, np.sqrt(np.abs(std_residuals)), alpha=0.4, s=20, color="#1a1a2e")
    z = np.polyfit(y_pred, np.sqrt(np.abs(std_residuals)), 1)
    ax.plot(
        sorted(y_pred),
        np.polyval(z, sorted(y_pred)),
        color="#e8002d",
        linewidth=1.5,
    )
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("√|Standardised Residuals|")
    ax.set_title("Scale-Location\n(ideal: flat red line)")
    ax.grid(True, alpha=0.3)

    # --- [1,1] Residual Histogram ---
    ax = axes[1, 1]
    ax.hist(residuals, bins=30, color="#1a1a2e", alpha=0.7, edgecolor="white")
    xmin, xmax = ax.get_xlim()
    x = np.linspace(xmin, xmax, 100)
    p = stats.norm.pdf(x, residuals.mean(), residuals.std())
    ax2 = ax.twinx()
    ax2.plot(x, p, color="#e8002d", linewidth=1.5, label="Normal PDF")
    ax2.set_yticks([])
    ax.set_xlabel("Residual (actual − predicted points)")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution\n(ideal: bell-shaped, centred at 0)")
    ax.grid(True, alpha=0.3)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(save_dir) / f"{model_name.lower().replace(' ', '_')}_residuals.png"
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Residual diagnostics saved → {save_path}")


def check_heteroscedasticity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Print Breusch-Pagan and White test results for heteroscedasticity.

    Args:
        y_true: Actual target values.
        y_pred: Model predictions.

    Notes:
        WHY Breusch-Pagan: The formal statistical test for whether residual
        variance is constant (homoscedastic). A small p-value (<0.05) means
        we reject constant variance — our OLS standard errors are unreliable
        and we should use HC3 robust standard errors instead.
    """
    residuals = y_true - y_pred
    from statsmodels.stats.diagnostic import het_breuschpagan
    X_test_const = sm.add_constant(y_pred.reshape(-1, 1))
    bp_stat, bp_pvalue, _, _ = het_breuschpagan(residuals, X_test_const)
    print(f"\n  Breusch-Pagan heteroscedasticity test:")
    print(f"    Statistic : {bp_stat:.4f}")
    print(f"    p-value   : {bp_pvalue:.4f}", end="  ")
    if bp_pvalue < 0.05:
        print("→ REJECT H₀: heteroscedasticity detected (use robust SEs)")
    else:
        print("→ FAIL TO REJECT H₀: no strong evidence of heteroscedasticity")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict[str, float]:
    """Compute and print RMSE, MAE, R² for a set of predictions.

    Args:
        y_true: Ground-truth target values.
        y_pred: Model predictions.
        label: Label string for the console output.

    Returns:
        Dictionary with keys 'rmse', 'mae', 'r2'.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    print(f"\n  [{label}] RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_baseline_pipeline() -> dict[str, dict[str, float]]:
    """Run the full baseline modelling pipeline.

    Returns:
        Dictionary with 'naive' and 'ols' metric dicts.
    """
    print("=" * 60)
    print("  Baseline Model Pipeline")
    print("=" * 60)

    # Load data
    if not Path(FEATURE_PATH).exists():
        raise FileNotFoundError(
            f"Feature file not found: '{FEATURE_PATH}'. "
            "Run features/feature_engineering.py first."
        )

    df = pd.read_csv(FEATURE_PATH)

    # Naive baseline
    df = compute_naive_baseline(df)
    train_df = df[df["season"].isin(TRAIN_YEARS)].dropna(subset=[TARGET])
    test_df = df[df["season"].isin(TEST_YEARS)].dropna(subset=[TARGET])

    if test_df.empty:
        print("[WARN] No test data for 2024. Evaluating on 2023.")
        test_df = df[df["season"] == 2023].dropna(subset=[TARGET])

    # Naive metrics
    naive_pred = test_df["naive_prediction"].fillna(train_df[TARGET].mean()).values
    naive_metrics = compute_metrics(test_df[TARGET].values, naive_pred, "Naive Baseline")
    plot_residual_diagnostics(test_df[TARGET].values, naive_pred, "Naive Baseline")

    # OLS regression
    ols_features = [
        "rolling_avg_points_last3", "points_momentum", "quali_position_avg",
        "dnf_rate_rolling", "constructor_reliability_score",
    ]
    available = [c for c in ols_features if c in df.columns]

    X_train = train_df[available].fillna(0)
    y_train = train_df[TARGET]
    X_test = test_df[available].fillna(0)
    y_test = test_df[TARGET]

    ols_model = run_ols(X_train, y_train, available)
    X_test_const = sm.add_constant(X_test.rename(columns=str), has_constant="add")
    ols_pred = ols_model.predict(X_test_const).values

    ols_metrics = compute_metrics(y_test.values, ols_pred, "OLS Regression")
    plot_residual_diagnostics(y_test.values, ols_pred, "OLS")
    check_heteroscedasticity(y_test.values, ols_pred)

    print("\n[Baseline Pipeline] Complete.")
    return {"naive": naive_metrics, "ols": ols_metrics}


if __name__ == "__main__":
    results = run_baseline_pipeline()
