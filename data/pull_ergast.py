"""
pull_ergast.py
==============
Pull historical F1 data from the Ergast Developer API.

The Ergast API (ergast.com/api/f1) is a free, community-maintained REST API
covering every Formula 1 season from 1950 to the present. It provides structured
JSON for race results, driver/constructor standings, qualifying results, pit stops,
and lap times.

Why Ergast alongside FastF1?
- FastF1 gives us granular within-race telemetry (sector times, tyre compounds).
- Ergast gives us multi-season historical context: career DNF rates, momentum over
  multiple races, constructor reliability patterns, and qualifying grid positions.
- Together they enable features that neither source could provide alone.

API documentation: http://ergast.com/mrd/
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL: str = "http://ergast.com/api/f1"
SEASONS: list[int] = list(range(2018, 2025))  # 2018–2024 inclusive
OUTPUT_DIR: str = "data/processed"
REQUEST_DELAY_S: float = 0.3   # WHY: Ergast asks users to rate-limit to 4 req/s
REQUEST_TIMEOUT_S: int = 15
MAX_RETRIES: int = 3


# ---------------------------------------------------------------------------
# Low-level HTTP helper
# ---------------------------------------------------------------------------

def _get(url: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Make a GET request to the Ergast API with retry logic.

    Args:
        url: Full endpoint URL.
        params: Optional query parameters (e.g. {"limit": 100}).

    Returns:
        Parsed JSON response as a dict.

    Raises:
        RuntimeError: If all retries are exhausted.

    Notes:
        WHY retries: Ergast is a free community server that occasionally has
        brief outages.  Three retries with exponential back-off avoids aborting
        a long pipeline run due to a transient 30-second hiccup.
    """
    default_params = {"format": "json", "limit": 1000}
    merged = {**default_params, **(params or {})}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=merged, timeout=REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            time.sleep(REQUEST_DELAY_S)
            return resp.json()
        except requests.RequestException as exc:
            print(f"  [WARN] {url} — attempt {attempt}/{MAX_RETRIES}: {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)  # exponential back-off: 2s, 4s, 8s
    raise RuntimeError(f"Ergast API failed after {MAX_RETRIES} retries: {url}")


# ---------------------------------------------------------------------------
# Race results
# ---------------------------------------------------------------------------

def pull_race_results(year: int) -> pd.DataFrame:
    """Fetch all race results for a single season.

    Endpoint: /api/f1/{year}/results.json
    Returns: finishing position, points, grid, status, fastest lap per driver per race.

    Args:
        year: The F1 season year.

    Returns:
        DataFrame with one row per driver per race.
    """
    # WHY limit=1000: a season has ~22 races × 20 drivers = 440 rows max.
    # Default Ergast limit is 30; we bump it to avoid pagination for this endpoint.
    url = f"{BASE_URL}/{year}/results.json"
    data = _get(url)
    races = data["MRData"]["RaceTable"]["Races"]

    rows: list[dict[str, Any]] = []
    for race in races:
        race_info = {
            "season": int(race["season"]),
            "round": int(race["round"]),
            "race_name": race["raceName"],
            "circuit_id": race["Circuit"]["circuitId"],
            "circuit_name": race["Circuit"]["circuitName"],
            "country": race["Circuit"]["Location"]["country"],
            "race_date": race["date"],
        }

        for result in race.get("Results", []):
            driver = result["Driver"]
            constructor = result["Constructor"]

            # WHY parse status carefully: "Finished", "+1 Lap", "+2 Laps" all
            # represent classified finishers. Anything else (Engine, Accident,
            # Collision, etc.) is a DNF — critical for the dnf_rate feature.
            status = result.get("status", "")
            is_dnf = int(
                not (status == "Finished" or status.startswith("+"))
            )

            fl = result.get("FastestLap", {})
            fl_time = fl.get("Time", {}).get("time", None)
            fl_rank = fl.get("rank", None)

            rows.append(
                {
                    **race_info,
                    "driver_id": driver["driverId"],
                    "driver_name": f"{driver['givenName']} {driver['familyName']}",
                    "driver_nationality": driver.get("nationality", ""),
                    "constructor_id": constructor["constructorId"],
                    "constructor_name": constructor["name"],
                    "grid": int(result.get("grid", 0)),
                    "position": _safe_int(result.get("position")),
                    "points": float(result.get("points", 0)),
                    "laps": int(result.get("laps", 0)),
                    "status": status,
                    "is_dnf": is_dnf,
                    "fastest_lap_time": fl_time,
                    "fastest_lap_rank": _safe_int(fl_rank),
                }
            )

    print(f"  [Results] {year}: {len(races)} races, {len(rows)} driver-race rows")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Qualifying results
# ---------------------------------------------------------------------------

def pull_qualifying_results(year: int) -> pd.DataFrame:
    """Fetch qualifying results for all races in a season.

    Endpoint: /api/f1/{year}/qualifying.json
    Returns: Q1/Q2/Q3 lap times and final qualifying position.

    Args:
        year: The F1 season year.

    Returns:
        DataFrame with one row per driver per qualifying session.

    Notes:
        WHY qualifying: Qualifying position (grid) is one of the strongest
        predictors of race finish position — especially on street circuits
        where overtaking is difficult.  The delta between quali position
        and finishing position captures race craft and strategy.
    """
    url = f"{BASE_URL}/{year}/qualifying.json"
    data = _get(url)
    races = data["MRData"]["RaceTable"]["Races"]

    rows: list[dict[str, Any]] = []
    for race in races:
        for result in race.get("QualifyingResults", []):
            driver = result["Driver"]
            constructor = result["Constructor"]
            rows.append(
                {
                    "season": int(race["season"]),
                    "round": int(race["round"]),
                    "driver_id": driver["driverId"],
                    "constructor_id": constructor["constructorId"],
                    "quali_position": _safe_int(result.get("position")),
                    "q1_time": result.get("Q1"),
                    "q2_time": result.get("Q2"),
                    "q3_time": result.get("Q3"),
                }
            )

    print(f"  [Qualifying] {year}: {len(rows)} rows")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver standings
# ---------------------------------------------------------------------------

def pull_driver_standings(year: int) -> pd.DataFrame:
    """Fetch end-of-season Drivers' Championship standings.

    Endpoint: /api/f1/{year}/driverStandings.json
    Returns: final championship position, points, wins per driver.

    Args:
        year: The F1 season year.

    Returns:
        DataFrame with one row per driver.
    """
    url = f"{BASE_URL}/{year}/driverStandings.json"
    data = _get(url)
    standings_lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not standings_lists:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for entry in standings_lists[0].get("DriverStandings", []):
        driver = entry["Driver"]
        constructor = entry["Constructors"][0] if entry["Constructors"] else {}
        rows.append(
            {
                "season": year,
                "championship_position": _safe_int(entry.get("position")),
                "driver_id": driver["driverId"],
                "driver_name": f"{driver['givenName']} {driver['familyName']}",
                "constructor_id": constructor.get("constructorId", ""),
                "constructor_name": constructor.get("name", ""),
                "season_points": float(entry.get("points", 0)),
                "season_wins": int(entry.get("wins", 0)),
            }
        )

    print(f"  [Driver Standings] {year}: {len(rows)} drivers")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Constructor standings
# ---------------------------------------------------------------------------

def pull_constructor_standings(year: int) -> pd.DataFrame:
    """Fetch end-of-season Constructors' Championship standings.

    Endpoint: /api/f1/{year}/constructorStandings.json
    Returns: final position, points, wins per constructor.

    Args:
        year: The F1 season year.
    """
    url = f"{BASE_URL}/{year}/constructorStandings.json"
    data = _get(url)
    standings_lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not standings_lists:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for entry in standings_lists[0].get("ConstructorStandings", []):
        constructor = entry["Constructor"]
        rows.append(
            {
                "season": year,
                "championship_position": _safe_int(entry.get("position")),
                "constructor_id": constructor["constructorId"],
                "constructor_name": constructor["name"],
                "season_points": float(entry.get("points", 0)),
                "season_wins": int(entry.get("wins", 0)),
            }
        )

    print(f"  [Constructor Standings] {year}: {len(rows)} constructors")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature engineering on Ergast data
# ---------------------------------------------------------------------------

def engineer_ergast_features(race_results: pd.DataFrame) -> pd.DataFrame:
    """Engineer historical performance features from Ergast race results.

    These features encode multi-race patterns that a single race result cannot
    capture: recent form, reliability, circuit familiarity, and strategy quality.

    Args:
        race_results: Concatenated multi-season race results from pull_race_results().

    Returns:
        DataFrame with engineered feature columns added, sorted by season/round.

    Features created:
        rolling_avg_points_last3      : Mean points over the last 3 races (recent form).
        home_race_flag                : 1 if the race is in the driver's home country.
        dnf_rate_season               : Proportion of races ended early this season.
        quali_vs_finish_delta         : Qualifying position minus finishing position
                                        (positive = gained places; negative = lost).
        constructor_reliability_score : 1 - constructor's DNF rate this season.
        points_momentum               : EWM-smoothed points series (α=0.3).
    """
    df = race_results.sort_values(["driver_id", "season", "round"]).copy()

    # --- rolling_avg_points_last3 ---
    # WHY window=3: short enough to capture current form, long enough to
    # smooth single-race outliers (safety car bonanzas, collision DNFs).
    # WHY min_periods=1: we don't want NaN for the first 2 races of a driver's season.
    df["rolling_avg_points_last3"] = (
        df.groupby("driver_id")["points"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    # --- home_race_flag ---
    # WHY: Drivers historically perform slightly better at their home Grand Prix
    # (crowd energy, local knowledge, extra motivation). This is a categorical
    # feature that the model can weight for specific circuits.
    _home_countries: dict[str, str] = {
        "max_verstappen": "Netherlands", "lewis_hamilton": "UK",
        "charles_leclerc": "Monaco", "lando_norris": "UK",
        "carlos_sainz": "Spain", "george_russell": "UK",
        "sergio_perez": "Mexico", "fernando_alonso": "Spain",
        "lance_stroll": "Canada", "oscar_piastri": "Australia",
        "esteban_ocon": "France", "pierre_gasly": "France",
        "valtteri_bottas": "Finland", "zhou_guanyu": "China",
        "kevin_magnussen": "Denmark", "nico_hulkenberg": "Germany",
        "yuki_tsunoda": "Japan", "daniel_ricciardo": "Australia",
        "alexander_albon": "Thailand", "logan_sargeant": "USA",
    }
    df["home_race_flag"] = df.apply(
        lambda r: int(
            _home_countries.get(r["driver_id"], "NONE") == r.get("country", "")
        ),
        axis=1,
    )

    # --- dnf_rate_season ---
    # WHY cumulative within season: we want the DNF rate *up to this point*
    # in the season, not the full-season rate (that would leak future data).
    df["dnf_cumsum"] = df.groupby(["driver_id", "season"])["is_dnf"].cumsum()
    df["race_count_cumsum"] = df.groupby(["driver_id", "season"]).cumcount() + 1
    df["dnf_rate_season"] = df["dnf_cumsum"] / df["race_count_cumsum"]

    # --- quali_vs_finish_delta ---
    # WHY: A driver who consistently improves from grid to finish is executing
    # great race strategy and/or has strong tyre management. A driver who falls
    # back despite a good qualifying position may have reliability issues.
    if "quali_position" in df.columns:
        df["quali_vs_finish_delta"] = df["quali_position"] - df["position"]
    else:
        df["quali_vs_finish_delta"] = df["grid"] - df["position"]

    # --- constructor_reliability_score ---
    # WHY constructor-level: mechanical failures are often correlated within
    # a team (shared power unit, hydraulics design). We model this at team level.
    constructor_dnf = (
        df.groupby(["constructor_id", "season", "round"])["is_dnf"]
        .mean()
        .reset_index()
        .rename(columns={"is_dnf": "constructor_dnf_rate_race"})
    )
    df = df.merge(constructor_dnf, on=["constructor_id", "season", "round"], how="left")
    df["constructor_reliability_score"] = 1.0 - df["constructor_dnf_rate_race"].fillna(0)

    # --- points_momentum (EWM) ---
    # WHY exponential weighting: recent races should matter more than races from
    # 10 rounds ago.  α=0.3 gives moderate recency bias — strong enough to capture
    # form changes, gentle enough not to overreact to a single bad race.
    df["points_momentum"] = (
        df.groupby("driver_id")["points"]
        .transform(lambda s: s.shift(1).ewm(alpha=0.3, min_periods=1).mean())
    )

    # --- grid_to_finish_avg (rolling) ---
    df["grid_to_finish_delta"] = df["grid"] - df["position"]
    df["grid_to_finish_avg"] = (
        df.groupby("driver_id")["grid_to_finish_delta"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    )

    return df.drop(columns=["dnf_cumsum", "race_count_cumsum"], errors="ignore")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_int(value: Any) -> Optional[int]:
    """Convert a value to int, returning None on failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run() -> None:
    """Pull all Ergast data for configured seasons and save to disk."""
    print("\n" + "=" * 55)
    print("  Ergast API Data Pull — Seasons 2018–2024")
    print("=" * 55)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    all_results: list[pd.DataFrame] = []
    all_qualifying: list[pd.DataFrame] = []
    all_driver_standings: list[pd.DataFrame] = []
    all_constructor_standings: list[pd.DataFrame] = []

    for year in SEASONS:
        print(f"\n  Year: {year}")
        try:
            results = pull_race_results(year)
            quali = pull_qualifying_results(year)
            driver_standings = pull_driver_standings(year)
            constructor_standings = pull_constructor_standings(year)

            all_results.append(results)
            all_qualifying.append(quali)
            all_driver_standings.append(driver_standings)
            all_constructor_standings.append(constructor_standings)

        except RuntimeError as exc:
            print(f"  [ERROR] {year}: {exc}")
            continue

    # Combine and merge
    if not all_results:
        print("[ERROR] No data pulled. Check API connectivity.")
        return

    results_df = pd.concat(all_results, ignore_index=True)
    quali_df = pd.concat(all_qualifying, ignore_index=True) if all_qualifying else pd.DataFrame()
    driver_standings_df = pd.concat(all_driver_standings, ignore_index=True)
    constructor_standings_df = pd.concat(all_constructor_standings, ignore_index=True)

    # Merge qualifying into results
    if not quali_df.empty:
        results_df = results_df.merge(
            quali_df[["season", "round", "driver_id", "quali_position"]],
            on=["season", "round", "driver_id"],
            how="left",
        )

    # Engineer features
    print("\n[Feature Engineering] Building Ergast features ...")
    results_df = engineer_ergast_features(results_df)

    # Save all outputs
    results_df.to_csv(Path(OUTPUT_DIR) / "ergast_historical.csv", index=False)
    driver_standings_df.to_csv(Path(OUTPUT_DIR) / "driver_standings.csv", index=False)
    constructor_standings_df.to_csv(Path(OUTPUT_DIR) / "constructor_standings.csv", index=False)

    print(f"\n[Save] ergast_historical.csv     — {len(results_df):,} rows")
    print(f"[Save] driver_standings.csv      — {len(driver_standings_df):,} rows")
    print(f"[Save] constructor_standings.csv — {len(constructor_standings_df):,} rows")
    print("\n[Ergast Pull] Complete.")


if __name__ == "__main__":
    run()
