"""
feature_engineering.py
=======================
Merge FastF1 telemetry data with Ergast historical data and produce the
final feature matrix used for modelling.

Design philosophy:
    Every feature here answers one question a constructor's strategy team
    would actually ask: "Is this driver fast? Consistent? Does the car hold
    together? Does the team execute under pressure?" We translate those
    qualitative questions into numeric signals derived from real data.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

FASTF1_2023 = "data/processed/fastf1_2023.csv"
FASTF1_2024 = "data/processed/fastf1_2024.csv"
ERGAST_PATH = "data/processed/ergast_historical.csv"
OUTPUT_PATH = "data/processed/features.csv"

# Feature columns that must be present in the final matrix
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

TARGET_COL: str = "points"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_fastf1_data() -> pd.DataFrame:
    """Load and combine FastF1 data for all available seasons.

    Returns:
        Combined DataFrame with columns from both FastF1 season files.
    """
    frames: list[pd.DataFrame] = []
    for path in [FASTF1_2023, FASTF1_2024]:
        if Path(path).exists():
            df = pd.read_csv(path)
            frames.append(df)
        else:
            print(f"[WARN] FastF1 file not found: {path} — skipping.")

    if not frames:
        print("[WARN] No FastF1 data found. Features will use Ergast only.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    # Standardise column names to lowercase for safe merging
    combined.columns = [c.lower() for c in combined.columns]
    return combined


def load_ergast_data() -> pd.DataFrame:
    """Load the Ergast historical race results and pre-engineered features.

    Returns:
        DataFrame with race results and Ergast-derived features.

    Raises:
        FileNotFoundError: If the Ergast file hasn't been pulled yet.
    """
    path = Path(ERGAST_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Ergast data not found at '{ERGAST_PATH}'. "
            "Run data/pull_ergast.py first."
        )
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Merge logic
# ---------------------------------------------------------------------------

def merge_sources(ergast: pd.DataFrame, fastf1: pd.DataFrame) -> pd.DataFrame:
    """Merge Ergast and FastF1 data on (season, round, driver_id).

    Args:
        ergast: Ergast historical results with engineered features.
        fastf1: FastF1 aggregated driver-race data.

    Returns:
        Merged DataFrame. If FastF1 is empty, returns Ergast with NaN
        placeholders for FastF1-derived columns.

    Notes:
        WHY left join on Ergast: Ergast is the ground truth for race results
        and points. FastF1 adds telemetry enrichment but may be missing for
        some older rounds. We never want to drop a result row because FastF1
        data was unavailable.
    """
    if fastf1.empty:
        merged = ergast.copy()
        for col in ["laptidemeans", "sector2means", "tyredegrate", "pitstopavgms",
                    "rainfallany", "tracktempmmean"]:
            if col not in merged.columns:
                merged[col] = np.nan
        return merged

    # Align key column names between sources
    fastf1_renamed = fastf1.rename(columns={
        "year": "season",
        "driver": "driver_id",
        "team": "constructor_id",
    })

    merge_keys = ["season", "round", "driver_id"]
    available_keys = [k for k in merge_keys if k in fastf1_renamed.columns]

    if len(available_keys) < 2:
        print("[WARN] Cannot merge FastF1: insufficient key columns. Using Ergast only.")
        return ergast

    # Drop duplicate non-key columns from FastF1 that already exist in Ergast
    ergast_cols = set(ergast.columns) - set(available_keys)
    fastf1_drop = [c for c in fastf1_renamed.columns
                   if c in ergast_cols and c not in available_keys]
    fastf1_renamed = fastf1_renamed.drop(columns=fastf1_drop, errors="ignore")

    merged = ergast.merge(fastf1_renamed, on=available_keys, how="left")
    print(f"[Merge] {len(ergast)} Ergast rows + FastF1 → {len(merged)} merged rows")
    return merged


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_avg_lap_delta_to_teammate(df: pd.DataFrame) -> pd.DataFrame:
    """Compute each driver's mean lap time delta versus their teammate.

    A negative delta means the driver is faster than their teammate on average.
    This is one of the clearest head-to-head performance signals available —
    it controls for car performance because both drivers share the same chassis.

    Args:
        df: Merged DataFrame with 'laptidemeans' and 'constructor_id' columns.

    Returns:
        df with 'avg_lap_delta_to_teammate' column added.
    """
    lap_col = next(
        (c for c in df.columns if "laptimemean" in c or "lagtimemeans" in c),
        None,
    )
    if lap_col is None:
        df["avg_lap_delta_to_teammate"] = np.nan
        return df

    # Compute team median lap time per race, then subtract driver's own time
    team_median = (
        df.groupby(["season", "round", "constructor_id"])[lap_col]
        .transform("median")
    )
    df["avg_lap_delta_to_teammate"] = df[lap_col] - team_median
    return df


def compute_tyre_deg_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Compute or forward-fill tyre degradation rate.

    Args:
        df: Merged DataFrame.

    Returns:
        df with 'tyre_deg_rate' column.
    """
    if "tyredegrate" in df.columns:
        df["tyre_deg_rate"] = df["tyredegrate"]
    elif "laptidemeans" in df.columns and "tyrelifemax" in df.columns:
        df["tyre_deg_rate"] = df["laptimedstds"] / df["tyrelifemax"].replace(0, np.nan)
    else:
        df["tyre_deg_rate"] = np.nan
    return df


def compute_pit_stop_avg_ms(df: pd.DataFrame) -> pd.DataFrame:
    """Map pit stop average milliseconds column.

    Args:
        df: Merged DataFrame.

    Returns:
        df with 'pit_stop_avg_ms' column.
    """
    if "pitstopavgms" in df.columns:
        df["pit_stop_avg_ms"] = df["pitstopavgms"]
    else:
        df["pit_stop_avg_ms"] = np.nan
    return df


def compute_quali_position_avg(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling 5-race average qualifying position per driver.

    WHY rolling average: a single qualifying result can be misleading (rain,
    grid penalty, engine change). A 5-race rolling average smooths anomalies
    and reflects true current single-lap pace.

    Args:
        df: Merged DataFrame with 'quali_position' column.

    Returns:
        df with 'quali_position_avg' column.
    """
    if "quali_position" not in df.columns:
        df["quali_position_avg"] = df.get("grid", pd.Series(np.nan, index=df.index))
        return df

    df = df.sort_values(["driver_id", "season", "round"])
    df["quali_position_avg"] = (
        df.groupby("driver_id")["quali_position"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    )
    return df


def compute_constructor_points_per_race_rolling5(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling 5-race constructor points average.

    WHY constructor-level: this captures the current competitiveness of the
    car, not just the driver. A strong car lifts both teammates; a weak car
    limits both. Keeping this separate from driver metrics allows the model
    to decompose driver vs. car contributions.

    Args:
        df: Merged DataFrame with 'constructor_id' and 'points' columns.

    Returns:
        df with 'constructor_points_per_race_rolling5' column.
    """
    # Sum both drivers' points per race per constructor
    constructor_pts = (
        df.groupby(["season", "round", "constructor_id"])["points"]
        .sum()
        .reset_index()
        .rename(columns={"points": "constructor_race_points"})
    )
    constructor_pts = constructor_pts.sort_values(["constructor_id", "season", "round"])
    constructor_pts["constructor_points_per_race_rolling5"] = (
        constructor_pts.groupby("constructor_id")["constructor_race_points"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    )

    df = df.merge(
        constructor_pts[["season", "round", "constructor_id", "constructor_points_per_race_rolling5"]],
        on=["season", "round", "constructor_id"],
        how="left",
    )
    return df


def compute_dnf_rate_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling 10-race DNF rate per driver.

    WHY 10-race window instead of season-to-date: season-to-date DNF rate
    conflates early-season reliability with current reliability. A rolling
    window captures whether the team has recently fixed recurring failures.

    Args:
        df: Merged DataFrame with 'is_dnf' column.

    Returns:
        df with 'dnf_rate_rolling' column.
    """
    if "is_dnf" not in df.columns:
        df["dnf_rate_rolling"] = 0.0
        return df

    df = df.sort_values(["driver_id", "season", "round"])
    df["dnf_rate_rolling"] = (
        df.groupby("driver_id")["is_dnf"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    )
    return df


def compute_weather_performance_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Compute driver's pace delta in wet vs. dry conditions.

    WHY this matters: some drivers (e.g. Senna, Schumacher, Hamilton) have
    historically been significantly faster relative to field in wet conditions.
    This feature lets the model capture rain specialists vs. those who struggle.

    Args:
        df: Merged DataFrame with 'rainfallany' and 'laptidemeans' columns.

    Returns:
        df with 'weather_performance_delta' column.
    """
    lap_col = next((c for c in df.columns if "laptimemean" in c), None)
    rain_col = next((c for c in df.columns if "rainfallany" in c), None)

    if lap_col is None or rain_col is None:
        df["weather_performance_delta"] = 0.0
        return df

    # For each driver, compute mean lap time in dry and wet races separately
    dry_avg = (
        df[df[rain_col] == 0]
        .groupby("driver_id")[lap_col]
        .mean()
        .rename("dry_mean_laptime")
    )
    wet_avg = (
        df[df[rain_col] == 1]
        .groupby("driver_id")[lap_col]
        .mean()
        .rename("wet_mean_laptime")
    )

    weather_delta = (wet_avg - dry_avg).rename("weather_performance_delta")

    # WHY fillna(0): drivers with no wet or no dry data get 0 delta
    # (neutral assumption — we don't know if they're better/worse)
    df = df.join(weather_delta, on="driver_id", how="left")
    df["weather_performance_delta"] = df["weather_performance_delta"].fillna(0.0)
    return df


def compute_avg_sector2_time(df: pd.DataFrame) -> pd.DataFrame:
    """Map sector 2 mean time column.

    Sector 2 is generally the 'technical' sector — the one with the most
    corners and the least dependence on straight-line speed. It's the best
    proxy for mechanical grip and driver smoothness.

    Args:
        df: Merged DataFrame.

    Returns:
        df with 'avg_sector2_time' column.
    """
    if "sector2means" in df.columns:
        df["avg_sector2_time"] = df["sector2means"]
    elif "sector2timemeans" in df.columns:
        df["avg_sector2_time"] = df["sector2timemeans"]
    else:
        df["avg_sector2_time"] = np.nan
    return df


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def build_features(
    save_path: str = OUTPUT_PATH,
) -> pd.DataFrame:
    """Run the full feature engineering pipeline end-to-end.

    Steps:
        1. Load Ergast historical data (required).
        2. Load FastF1 data (optional — gracefully degraded if missing).
        3. Merge sources.
        4. Compute all feature columns.
        5. Validate that required feature columns exist.
        6. Save to disk.

    Args:
        save_path: Where to write the feature CSV.

    Returns:
        Final feature DataFrame.
    """
    print("=" * 55)
    print("  Feature Engineering Pipeline")
    print("=" * 55)

    # Load
    ergast = load_ergast_data()
    fastf1 = load_fastf1_data()

    # Merge
    df = merge_sources(ergast, fastf1)

    # Compute features
    df = compute_avg_lap_delta_to_teammate(df)
    df = compute_avg_sector2_time(df)
    df = compute_tyre_deg_rate(df)
    df = compute_pit_stop_avg_ms(df)
    df = compute_quali_position_avg(df)
    df = compute_constructor_points_per_race_rolling5(df)
    df = compute_dnf_rate_rolling(df)
    df = compute_weather_performance_delta(df)

    # Map Ergast features that are already computed
    for col in ["points_momentum", "rolling_avg_points_last3", "home_race_flag",
                "quali_vs_finish_delta", "constructor_reliability_score",
                "grid_to_finish_avg"]:
        if col not in df.columns:
            df[col] = np.nan

    # Validate
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"[WARN] Missing features (will be NaN): {missing}")
        for c in missing:
            df[c] = np.nan

    # Save
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"\n[Save] features.csv — {len(df):,} rows, {len(df.columns)} columns → {save_path}")

    return df


# ---------------------------------------------------------------------------
# explain_features — learning hook
# ---------------------------------------------------------------------------

def explain_features() -> None:
    """Print a plain-English explanation of every feature and why it matters.

    Call this from the command line or a notebook to understand the feature
    set before diving into models. Designed to be readable out loud in an
    interview or team review.
    """
    explanations = {
        "avg_lap_delta_to_teammate": (
            "How much slower (or faster) a driver's average lap time is "
            "compared to their teammate. Negative = faster than teammate. "
            "WHY: Both teammates share the same car, so this isolates driver "
            "skill from car performance — the cleanest head-to-head metric available."
        ),
        "avg_sector2_time": (
            "The driver's average Sector 2 time in seconds. Sector 2 typically "
            "contains the most technical corners. WHY: It's the best proxy for "
            "mechanical grip and driver smoothness, less influenced by engine "
            "power (Sector 1/3 often have long straights)."
        ),
        "tyre_deg_rate": (
            "Lap time standard deviation divided by average tyre life. "
            "WHY: As tyres degrade, lap times become more variable. A driver "
            "with low deg rate can push harder for longer, enabling more "
            "flexible strategy — often decisive in title fights."
        ),
        "pit_stop_avg_ms": (
            "Constructor's average pit stop duration in milliseconds. "
            "WHY: Pit stops are pure constructor performance — driver has almost "
            "no influence. A 200ms faster stop per pit every race = 4+ seconds "
            "over a season, often the margin between P1 and P2 in standings."
        ),
        "quali_position_avg": (
            "Rolling 5-race average qualifying position. WHY: Qualifying position "
            "is the single strongest predictor of finishing position, especially "
            "on street circuits. A rolling average smooths one-off anomalies "
            "(rain, grid penalties, engine changes)."
        ),
        "points_momentum": (
            "Exponentially weighted moving average of points, α=0.3. "
            "WHY: Recent races matter more than older ones. EWM with α=0.3 "
            "strikes a balance — recent form drives the signal but a single "
            "outlier race doesn't dominate. Think of it as a confidence score."
        ),
        "constructor_points_per_race_rolling5": (
            "Rolling 5-race average of total constructor points per race. "
            "WHY: This captures the current car's competitiveness. A constructor "
            "on an upgrade trajectory will show rising values; one bringing "
            "older parts will show a plateau or decline."
        ),
        "dnf_rate_rolling": (
            "Rolling 10-race did-not-finish rate per driver. "
            "WHY: Reliability is partially stochastic but persistent — a power "
            "unit design flaw causes multiple retirements. Rolling (not season) "
            "captures whether a recent fix resolved a pattern of issues."
        ),
        "weather_performance_delta": (
            "Driver's average lap time in wet races minus average in dry races. "
            "WHY: Rain randomises the field in ways car performance alone can't "
            "explain. A driver with strong wet-pace can gain 10+ positions on "
            "a wet race day — this feature flags those specialists."
        ),
        "rolling_avg_points_last3": (
            "Mean points over the last 3 races. WHY: Short-window form indicator. "
            "Complements points_momentum — where EWM is smooth, this metric is "
            "crisp and reacts faster to sudden improvement or deterioration."
        ),
        "home_race_flag": (
            "Binary: 1 if the race is in the driver's home country. "
            "WHY: Historical data shows drivers average slightly more points at "
            "their home race — additional motivation, crowd energy, local circuit "
            "knowledge from years of karting nearby."
        ),
        "quali_vs_finish_delta": (
            "Qualifying position minus finishing position. Positive = gained places. "
            "WHY: A driver who consistently out-performs their grid spot has strong "
            "race craft — tyre management, overtaking ability, strategic flexibility. "
            "Consistent negative delta (loses places) may indicate poor race pace."
        ),
        "constructor_reliability_score": (
            "1 minus the constructor's DNF rate for the current season. "
            "WHY: Mechanical reliability is a team-level asset. A score near 1.0 "
            "means the car is finishing almost every race; near 0.5 means every "
            "other car retires — a massive points handicap in a title fight."
        ),
        "grid_to_finish_avg": (
            "Rolling 5-race average of (grid position - finish position). "
            "WHY: Similar to quali_vs_finish_delta but smoothed. This reveals "
            "systematic race-craft trends vs. one-off results. A team with "
            "negative rolling delta may have a tyre strategy problem."
        ),
    }

    width = 70
    print("\n" + "=" * width)
    print("  FEATURE EXPLANATIONS — F1 Championship Forecasting Model")
    print("=" * width)

    for i, (feat, desc) in enumerate(explanations.items(), start=1):
        print(f"\n{i:>2}. {feat}")
        print(f"    {desc}")

    print("\n" + "=" * width)
    print(f"  Total: {len(explanations)} features")
    print("=" * width + "\n")


# ---------------------------------------------------------------------------
# __main__ — feature correlation matrix
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Print plain-English explanations first
    explain_features()

    # Build or load feature matrix
    feature_path = Path(OUTPUT_PATH)
    if feature_path.exists():
        df = pd.read_csv(feature_path)
    else:
        print("Building feature matrix from raw data ...")
        df = build_features()

    # Correlation matrix with interpretation
    feat_df = df[FEATURE_COLS].dropna()
    corr = feat_df.corr().round(3)

    print("\n" + "=" * 70)
    print("  FEATURE CORRELATION MATRIX (Pearson, pairwise complete)")
    print("=" * 70)
    print(corr.to_string())

    # Flag high correlations (potential multicollinearity)
    print("\n  HIGH CORRELATIONS (|r| > 0.7) — watch for multicollinearity:")
    high_corr = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            val = corr.iloc[i, j]
            if abs(val) > 0.7:
                high_corr.append(
                    f"    {corr.columns[i]} ↔ {corr.columns[j]} : r={val:.3f}"
                )

    if high_corr:
        print("\n".join(high_corr))
        print(
            "\n  INTERPRETATION: High correlation means these features carry "
            "similar information. Ridge/Lasso regression handles this via "
            "regularization — this is why we chose regularized models over OLS."
        )
    else:
        print("  None found above 0.7 threshold.")

    print()
