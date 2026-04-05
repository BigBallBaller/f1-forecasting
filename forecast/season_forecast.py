"""
season_forecast.py
==================
Monte Carlo simulation for the 2025 F1 Drivers' and Constructors' Championship.

Approach:
    1. Load the 2025 race calendar from Ergast API.
    2. Load current 2025 standings (actual points from completed races).
    3. For remaining races: predict points per driver using the trained XGBoost model.
    4. Simulate 1,000 seasons by injecting noise drawn from the model's residual
       distribution, producing a full probability distribution over final standings.
    5. Report: most likely Drivers' Champion, most likely Constructors' Champion,
       win probability for each, and point distribution percentiles.

## INTERVIEW TALKING POINT:
-----------------------------------------------------------------------
1. WHY MONTE CARLO FOR CHAMPIONSHIP FORECASTING
   A single point prediction ("Norris will score 18 points in Bahrain") gives
   no uncertainty information. Championship margins can be decided by one
   crash, one safety car, one engine failure. Monte Carlo propagates uncertainty
   through the entire remaining season: 1,000 simulated seasons × remaining races
   × 20 drivers. The output is a probability distribution over final standings,
   not a single deterministic forecast.

2. ALEATORIC vs. EPISTEMIC UNCERTAINTY
   Aleatoric (irreducible) — randomness in the world: crashes, rain, safety cars.
     → Captured by residual noise term (σ from model's prediction error).
     → Cannot be reduced with more data.
   Epistemic (reducible) — uncertainty about the model itself.
     → Could be captured with an ensemble of models or Bayesian regression.
     → Reduces as we train on more seasons.
   This implementation primarily captures aleatoric uncertainty.

3. BOOTSTRAPPING RESIDUALS vs. PARAMETRIC NOISE
   We draw noise from N(0, σ_residual) where σ is the model's empirical RMSE
   on the test set. This is principled because it ties the uncertainty in
   simulations directly to the observed model error — not an arbitrary choice.
   A Bayesian approach would additionally vary the model's parameters themselves.
-----------------------------------------------------------------------
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ERGAST_BASE = "http://ergast.com/api/f1"

# F1 points system (2010-present, Sprint races excluded for simplicity)
F1_POINTS_MAP: dict[int, int] = {
    1: 25, 2: 18, 3: 15, 4: 12, 5: 10,
    6: 8,  7: 6,  8: 4,  9: 2, 10: 1,
}

N_SIMULATIONS = 1_000
RANDOM_STATE = 42

FEATURE_COLS: list[str] = [
    "avg_lap_delta_to_teammate", "avg_sector2_time", "tyre_deg_rate",
    "pit_stop_avg_ms", "quali_position_avg", "points_momentum",
    "constructor_points_per_race_rolling5", "dnf_rate_rolling",
    "weather_performance_delta", "grid_to_finish_avg",
    "rolling_avg_points_last3", "home_race_flag",
    "quali_vs_finish_delta", "constructor_reliability_score",
]


# ---------------------------------------------------------------------------
# Calendar loading
# ---------------------------------------------------------------------------

def load_2025_calendar() -> pd.DataFrame:
    """Fetch the 2025 F1 race calendar from the Ergast API.

    Falls back to a hard-coded calendar if Ergast is unreachable,
    ensuring the pipeline runs offline or during API downtime.

    Returns:
        DataFrame with columns: round, race_name, circuit, date, country.
    """
    url = f"{ERGAST_BASE}/2025.json"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        races = resp.json()["MRData"]["RaceTable"]["Races"]
        calendar = pd.DataFrame([{
            "round": int(r["round"]),
            "race_name": r["raceName"],
            "circuit": r["Circuit"]["circuitName"],
            "date": pd.to_datetime(r["date"]),
            "country": r["Circuit"]["Location"]["country"],
        } for r in races])
        print(f"[Calendar] {len(calendar)} races from Ergast API.")
        return calendar
    except Exception as exc:
        print(f"[Calendar] Ergast unavailable ({exc}); using hard-coded 2025 calendar.")
        return _hardcoded_2025_calendar()


def _hardcoded_2025_calendar() -> pd.DataFrame:
    """Return the hard-coded 2025 F1 calendar as a fallback."""
    races = [
        (1,  "Australian Grand Prix",     "Albert Park",                  "2025-03-16", "Australia"),
        (2,  "Chinese Grand Prix",         "Shanghai International",       "2025-03-23", "China"),
        (3,  "Japanese Grand Prix",        "Suzuka",                       "2025-04-06", "Japan"),
        (4,  "Bahrain Grand Prix",         "Bahrain International",        "2025-04-13", "Bahrain"),
        (5,  "Saudi Arabian Grand Prix",   "Jeddah Corniche",              "2025-04-20", "Saudi Arabia"),
        (6,  "Miami Grand Prix",           "Miami International",          "2025-05-04", "USA"),
        (7,  "Emilia Romagna Grand Prix",  "Autodromo Enzo e Dino Ferrari","2025-05-18", "Italy"),
        (8,  "Monaco Grand Prix",          "Circuit de Monaco",            "2025-05-25", "Monaco"),
        (9,  "Spanish Grand Prix",         "Circuit de Barcelona-Catalunya","2025-06-01","Spain"),
        (10, "Canadian Grand Prix",        "Circuit Gilles Villeneuve",    "2025-06-15", "Canada"),
        (11, "Austrian Grand Prix",        "Red Bull Ring",                "2025-06-29", "Austria"),
        (12, "British Grand Prix",         "Silverstone",                  "2025-07-06", "UK"),
        (13, "Belgian Grand Prix",         "Circuit de Spa-Francorchamps", "2025-07-27", "Belgium"),
        (14, "Hungarian Grand Prix",       "Hungaroring",                  "2025-08-03", "Hungary"),
        (15, "Dutch Grand Prix",           "Circuit Zandvoort",            "2025-08-31", "Netherlands"),
        (16, "Italian Grand Prix",         "Autodromo Nazionale Monza",    "2025-09-07", "Italy"),
        (17, "Azerbaijan Grand Prix",      "Baku City Circuit",            "2025-09-21", "Azerbaijan"),
        (18, "Singapore Grand Prix",       "Marina Bay Street Circuit",    "2025-10-05", "Singapore"),
        (19, "United States Grand Prix",   "Circuit of the Americas",      "2025-10-19", "USA"),
        (20, "Mexico City Grand Prix",     "Autodromo Hermanos Rodriguez", "2025-10-26", "Mexico"),
        (21, "Brazilian Grand Prix",       "Autodromo Jose Carlos Pace",   "2025-11-09", "Brazil"),
        (22, "Las Vegas Grand Prix",       "Las Vegas Strip Circuit",      "2025-11-22", "USA"),
        (23, "Qatar Grand Prix",           "Lusail International",         "2025-11-30", "Qatar"),
        (24, "Abu Dhabi Grand Prix",       "Yas Marina",                   "2025-12-07", "UAE"),
    ]
    df = pd.DataFrame(races, columns=["round", "race_name", "circuit", "date", "country"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Current standings
# ---------------------------------------------------------------------------

def load_current_2025_standings() -> pd.DataFrame:
    """Fetch actual 2025 Drivers' Championship standings from Ergast.

    Returns:
        DataFrame with columns: driver_id, driver_name, constructor_id,
        constructor, points, wins.

    Notes:
        WHY we need this: the simulation only needs to forecast *remaining*
        races. Actual points from completed races are the fixed starting point.
    """
    url = f"{ERGAST_BASE}/2025/driverStandings.json"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        standings_lists = resp.json()["MRData"]["StandingsTable"]["StandingsLists"]

        if not standings_lists:
            print("[Standings] Season not started; all drivers at 0 points.")
            return pd.DataFrame(columns=[
                "driver_id", "driver_name", "constructor_id", "constructor", "points", "wins"
            ])

        rows = []
        for entry in standings_lists[0]["DriverStandings"]:
            d = entry["Driver"]
            c = entry["Constructors"][0] if entry["Constructors"] else {}
            rows.append({
                "driver_id": d["driverId"],
                "driver_name": f"{d['givenName']} {d['familyName']}",
                "constructor_id": c.get("constructorId", "unknown"),
                "constructor": c.get("name", "Unknown"),
                "points": float(entry["points"]),
                "wins": int(entry["wins"]),
            })

        df = pd.DataFrame(rows)
        print(f"[Standings] {len(df)} drivers loaded from Ergast.")
        return df

    except Exception as exc:
        print(f"[Standings] Could not fetch ({exc}); starting all at 0.")
        return pd.DataFrame(columns=[
            "driver_id", "driver_name", "constructor_id", "constructor", "points", "wins"
        ])


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str = "models/saved/xgboost_model.pkl") -> Any:
    """Load a trained model from disk.

    Args:
        model_path: Path to the pickle file.

    Returns:
        Deserialised model with a .predict() method.

    Raises:
        FileNotFoundError: If the model file doesn't exist.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Run models/gradient_boost_model.py first."
        )
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[Model] Loaded: {model_path}")
    return model


# ---------------------------------------------------------------------------
# Simulation core
# ---------------------------------------------------------------------------

def _points_from_order(
    noisy_scores: np.ndarray,
    driver_ids: list[str],
) -> np.ndarray:
    """Convert continuous scores to discrete F1 championship points.

    Ranks drivers by score (higher = better), maps to the F1 points schedule.

    Args:
        noisy_scores: Continuous prediction + noise array, one value per driver.
        driver_ids: Ordered driver ID list (parallel to noisy_scores).

    Returns:
        Array of F1 points per driver (0 for P11 and below).
    """
    order = np.argsort(noisy_scores)[::-1]  # best score = P1
    pts = np.zeros(len(driver_ids))
    for finish_pos, driver_idx in enumerate(order, start=1):
        pts[driver_idx] = F1_POINTS_MAP.get(finish_pos, 0)
    return pts


def simulate_remaining_season(
    model: Any,
    feature_data: pd.DataFrame,
    driver_ids: list[str],
    n_simulations: int = N_SIMULATIONS,
    residual_std: float = 5.0,
) -> pd.DataFrame:
    """Run Monte Carlo simulation for all remaining 2025 races.

    Args:
        model: Trained model with .predict(X) method.
        feature_data: One row per (driver_id, race_round), columns = FEATURE_COLS
                      plus 'driver_id' and 'race_round'.
        driver_ids: Canonical ordered list of driver IDs in the simulation.
        n_simulations: Number of Monte Carlo iterations.
        residual_std: Noise std drawn from N(0, σ). Set to model's test RMSE for
                      principled uncertainty quantification.

    Returns:
        DataFrame (n_simulations × n_drivers): simulated remaining-race points totals.
    """
    remaining_rounds = sorted(feature_data["race_round"].unique())
    feature_cols = [c for c in FEATURE_COLS if c in feature_data.columns]
    rng = np.random.default_rng(RANDOM_STATE)

    sim_points = np.zeros((n_simulations, len(driver_ids)))
    print(
        f"[Simulation] {n_simulations} sims × {len(remaining_rounds)} races × "
        f"{len(driver_ids)} drivers ..."
    )

    for race_round in remaining_rounds:
        race_df = (
            feature_data[feature_data["race_round"] == race_round]
            .set_index("driver_id")
            .reindex(driver_ids)  # ensure consistent ordering
        )

        X_race = race_df[feature_cols].fillna(0.0)
        # WHY predict once and add noise per simulation: calling model.predict()
        # inside the simulation loop would be 1000× slower with no benefit —
        # the model's output is deterministic given the features.
        base_preds = model.predict(X_race).astype(float)

        for sim_idx in range(n_simulations):
            # Aleatoric noise: independent per driver per race
            noise = rng.normal(0.0, residual_std, size=len(driver_ids))
            race_pts = _points_from_order(base_preds + noise, driver_ids)
            sim_points[sim_idx] += race_pts

    return pd.DataFrame(sim_points, columns=driver_ids)


# ---------------------------------------------------------------------------
# Championship probabilities
# ---------------------------------------------------------------------------

def championship_probabilities(simulations: pd.DataFrame) -> pd.DataFrame:
    """Compute each driver's probability of winning the championship.

    Args:
        simulations: (n_sims × n_drivers) total final-season point simulations.

    Returns:
        DataFrame sorted by win_probability with percentile columns.
    """
    n_sims = len(simulations)
    winner_counts = simulations.idxmax(axis=1).value_counts()

    rows = []
    for driver_id in simulations.columns:
        wins = winner_counts.get(driver_id, 0)
        col = simulations[driver_id]
        rows.append({
            "driver_id": driver_id,
            "win_probability_pct": round(wins / n_sims * 100, 2),
            "avg_final_points": round(col.mean(), 1),
            "p10_points": round(col.quantile(0.10), 1),
            "p50_points": round(col.quantile(0.50), 1),
            "p90_points": round(col.quantile(0.90), 1),
        })

    return pd.DataFrame(rows).sort_values("win_probability_pct", ascending=False).reset_index(drop=True)


def constructors_probabilities(
    simulations: pd.DataFrame,
    driver_constructor_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate driver simulations to constructor level and compute win probs.

    Args:
        simulations: (n_sims × n_drivers) total season points (drivers only).
        driver_constructor_map: Maps driver_id → constructor_id string.

    Returns:
        DataFrame sorted by constructor win probability.
    """
    constructors = list(set(driver_constructor_map.values()))
    ctor_sims = pd.DataFrame(0.0, index=simulations.index, columns=constructors)

    for d_id, c_id in driver_constructor_map.items():
        if d_id in simulations.columns and c_id in ctor_sims.columns:
            ctor_sims[c_id] += simulations[d_id]

    n_sims = len(ctor_sims)
    winner_counts = ctor_sims.idxmax(axis=1).value_counts()

    rows = []
    for ctor in constructors:
        wins = winner_counts.get(ctor, 0)
        col = ctor_sims[ctor]
        rows.append({
            "constructor_id": ctor,
            "win_probability_pct": round(wins / n_sims * 100, 2),
            "avg_final_points": round(col.mean(), 1),
            "p50_points": round(col.quantile(0.50), 1),
        })

    return pd.DataFrame(rows).sort_values("win_probability_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Synthetic feature generator (demo fallback)
# ---------------------------------------------------------------------------

def _synthetic_features(
    remaining_rounds: list[int],
    driver_ids: list[str],
) -> pd.DataFrame:
    """Generate random-but-structured feature data for demo/testing purposes.

    Used when data/processed/features_2025.csv doesn't exist yet.
    Real features would come from FastF1 + Ergast for completed 2025 races.

    Args:
        remaining_rounds: Race round numbers not yet completed.
        driver_ids: List of driver ID strings.

    Returns:
        DataFrame with synthetic feature values, one row per (driver, round).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for rnd in remaining_rounds:
        for d_id in driver_ids:
            row: dict[str, Any] = {"driver_id": d_id, "race_round": rnd}
            for col in FEATURE_COLS:
                row[col] = float(rng.normal(0.0, 1.0))
            rows.append(row)
    df = pd.DataFrame(rows)
    print(f"[Synthetic] Generated {len(df)} demo feature rows.")
    return df


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_season_forecast(
    model_path: str = "models/saved/xgboost_model.pkl",
    feature_path: str = "data/processed/features_2025.csv",
    n_simulations: int = N_SIMULATIONS,
    residual_std: float = 5.0,
    save_path: str = "forecast/2025_season_forecast.csv",
) -> dict[str, Any]:
    """Run the full 2025 season Monte Carlo forecast.

    Args:
        model_path: Path to the saved XGBoost model.
        feature_path: Path to pre-built 2025 driver features.
        n_simulations: Number of Monte Carlo iterations.
        residual_std: Noise standard deviation — set to model's test RMSE
                      for calibrated uncertainty.
        save_path: Output CSV path.

    Returns:
        Dict with keys: calendar, standings, simulations, driver_forecast,
        constructor_forecast.
    """
    print("=" * 65)
    print("  2025 F1 SEASON FORECAST — Monte Carlo Pipeline")
    print("=" * 65)

    calendar = load_2025_calendar()
    standings = load_current_2025_standings()
    model = load_model(model_path)

    # Identify remaining races
    today = pd.Timestamp.today().normalize()
    remaining = calendar[calendar["date"] > today]
    remaining_rounds = sorted(remaining["round"].tolist())
    print(f"[Pipeline] {len(remaining_rounds)} races remaining: rounds {remaining_rounds}")

    # Load or generate features
    feat_path = Path(feature_path)
    if feat_path.exists():
        feature_data = pd.read_csv(feat_path)
        feature_data = feature_data[feature_data["race_round"].isin(remaining_rounds)]
        print(f"[Features] {len(feature_data)} rows from {feature_path}")
    else:
        driver_ids = (
            standings["driver_id"].tolist()
            if not standings.empty
            else [f"driver_{i:02d}" for i in range(1, 21)]
        )
        feature_data = _synthetic_features(remaining_rounds, driver_ids)

    driver_ids = sorted(feature_data["driver_id"].unique().tolist())

    # Simulate
    sim_remaining = simulate_remaining_season(
        model, feature_data, driver_ids,
        n_simulations=n_simulations,
        residual_std=residual_std,
    )

    # Add actual points from completed races
    if not standings.empty:
        standings_map = dict(zip(standings["driver_id"], standings["points"]))
        for d_id in sim_remaining.columns:
            sim_remaining[d_id] += standings_map.get(d_id, 0.0)

    # Championship probabilities
    driver_forecast = championship_probabilities(sim_remaining)

    # Constructors
    if not standings.empty and "constructor_id" in standings.columns:
        d_c_map = dict(zip(standings["driver_id"], standings["constructor_id"]))
    else:
        # Generic fallback pairing
        d_c_map = {d: f"team_{i // 2}" for i, d in enumerate(driver_ids)}

    constructor_forecast = constructors_probabilities(sim_remaining, d_c_map)

    # Save
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    driver_forecast.to_csv(save_path, index=False)
    print(f"\n[Save] Forecast → {save_path}")

    # Console summary
    print("\n" + "=" * 65)
    print("  2025 DRIVERS' CHAMPIONSHIP FORECAST (top 10)")
    print("=" * 65)
    print(f"  {'Driver':<28} {'Win%':>6} {'P50 pts':>9} {'P10-P90':>14}")
    print(f"  {'-'*62}")
    for _, row in driver_forecast.head(10).iterrows():
        print(
            f"  {row['driver_id']:<28} {row['win_probability_pct']:>5.1f}%"
            f" {row['p50_points']:>9.0f}"
            f"   [{row['p10_points']:.0f}–{row['p90_points']:.0f}]"
        )

    print("\n  CONSTRUCTORS' CHAMPIONSHIP FORECAST")
    print(f"  {'-'*62}")
    for _, row in constructor_forecast.iterrows():
        print(
            f"  {row['constructor_id']:<28} {row['win_probability_pct']:>5.1f}%"
            f" {row['p50_points']:>9.0f} pts (median)"
        )

    top_driver = driver_forecast.iloc[0]
    top_constructor = constructor_forecast.iloc[0]
    print(f"\n  MOST LIKELY DRIVERS' CHAMPION : {top_driver['driver_id']} "
          f"({top_driver['win_probability_pct']:.1f}% confidence)")
    print(f"  MOST LIKELY CONSTRUCTORS' WINNER: {top_constructor['constructor_id']} "
          f"({top_constructor['win_probability_pct']:.1f}% confidence)")
    print("=" * 65 + "\n")

    return {
        "calendar": calendar,
        "standings": standings,
        "simulations": sim_remaining,
        "driver_forecast": driver_forecast,
        "constructor_forecast": constructor_forecast,
    }


if __name__ == "__main__":
    results = run_season_forecast(
        model_path="models/saved/xgboost_model.pkl",
        feature_path="data/processed/features_2025.csv",
        n_simulations=1_000,
        residual_std=5.0,
        save_path="forecast/2025_season_forecast.csv",
    )
