"""
pull_fastf1.py
==============
Pull F1 telemetry and timing data using the FastF1 library.

FastF1 is an open-source Python package that wraps the same timing data feed
that F1 teams use during race weekends. Real constructor data scientists access
a proprietary version of this feed in real time; FastF1 gives us post-race
access to the same granular data: lap times accurate to milliseconds, sector
splits, tyre compounds, pit timing, speed traps, and weather telemetry.

Why this matters: raw race results (Ergast) tell you *who* scored points.
FastF1 tells you *how* and *why* — whether a driver was managing tyres,
how quickly the pit crew worked, whether a team struggled in wet conditions.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Optional

import fastf1
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR: str = os.getenv("FASTF1_CACHE_DIR", "data/cache/fastf1")
OUTPUT_DIR: str = "data/processed"
SEASONS: list[int] = [2023, 2024]

# Columns we keep from the laps DataFrame — everything else is noise
LAP_COLS: list[str] = [
    "Driver", "Team", "LapNumber", "LapTime", "Sector1Time", "Sector2Time",
    "Sector3Time", "Compound", "TyreLife", "FreshTyre", "Stint",
    "PitOutTime", "PitInTime", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "TrackStatus", "IsAccurate",
]


# ---------------------------------------------------------------------------
# Cache setup
# ---------------------------------------------------------------------------

def enable_cache() -> None:
    """Enable FastF1's local disk cache to avoid re-downloading data.

    FastF1 fetches data from the F1 timing API and the OpenF1 endpoint.
    Without caching every run re-downloads hundreds of MB.  With caching,
    a season takes ~30 seconds on the first run and <1 second on subsequent runs.
    """
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    print(f"[FastF1] Cache enabled at: {CACHE_DIR}")


# ---------------------------------------------------------------------------
# Session loaders
# ---------------------------------------------------------------------------

def load_race_session(year: int, round_number: int) -> Optional[fastf1.core.Session]:
    """Load a single race session from the FastF1 API / cache.

    Args:
        year: Season year (e.g. 2023).
        round_number: Race round within the season (1-indexed).

    Returns:
        A loaded FastF1 Session object, or None if loading fails.

    Notes:
        WHY load('R'): 'R' = Race session. Other options: 'Q' (Qualifying),
        'FP1'/'FP2'/'FP3' (Practice), 'S' (Sprint). We use Race because
        that's where championship points are awarded.
    """
    try:
        # WHY laps=True, telemetry=True, weather=True:
        # FastF1 lazy-loads data — you must declare what you need upfront.
        # Telemetry adds GPS+throttle+brake channels; we skip it here for speed
        # and use aggregated sector/speed trap data instead.
        session = fastf1.get_session(year, round_number, "R")
        session.load(laps=True, telemetry=False, weather=True, messages=False)
        return session
    except Exception as exc:
        print(f"  [WARN] Round {round_number} ({year}): {exc}")
        return None


def load_qualifying_session(year: int, round_number: int) -> Optional[fastf1.core.Session]:
    """Load the qualifying session for a given race weekend.

    Args:
        year: Season year.
        round_number: Race round number.

    Returns:
        Loaded FastF1 Session or None on failure.
    """
    try:
        session = fastf1.get_session(year, round_number, "Q")
        session.load(laps=True, telemetry=False, weather=False, messages=False)
        return session
    except Exception as exc:
        print(f"  [WARN] Qualifying Round {round_number} ({year}): {exc}")
        return None


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def extract_lap_data(session: fastf1.core.Session, year: int, round_number: int) -> pd.DataFrame:
    """Extract per-lap timing and tyre data from a race session.

    Args:
        session: A loaded FastF1 race Session.
        year: Season year (added as a column for later merging).
        round_number: Race round number.

    Returns:
        DataFrame with one row per lap, cleaned and typed.
    """
    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    # Keep only the columns we care about (some may not exist in older seasons)
    available_cols = [c for c in LAP_COLS if c in laps.columns]
    laps = laps[available_cols].copy()

    # Add context columns
    laps["Year"] = year
    laps["Round"] = round_number
    laps["EventName"] = session.event["EventName"]
    laps["CircuitName"] = session.event.get("OfficialEventName", session.event["EventName"])

    # WHY convert timedelta to seconds: downstream models need numeric features.
    # Pandas represents F1 lap times as timedelta64; convert to float seconds.
    for time_col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
        if time_col in laps.columns:
            laps[f"{time_col}Seconds"] = laps[time_col].dt.total_seconds()

    # WHY IsAccurate filter: FastF1 flags laps with timing gaps or safety car
    # periods as inaccurate.  We keep them but mark them so feature engineering
    # can filter if needed.
    if "IsAccurate" not in laps.columns:
        laps["IsAccurate"] = True

    # Pit stop duration in milliseconds: inferred from PitIn/PitOut lap delta
    # WHY milliseconds: pit stop differences are on the order of 200–500ms;
    # working in seconds would lose meaningful resolution.
    if "PitInTime" in laps.columns and "PitOutTime" in laps.columns:
        pit_in_s = laps["PitInTime"].dt.total_seconds()
        pit_out_s = laps["PitOutTime"].dt.total_seconds()
        laps["PitStopDurationMs"] = ((pit_out_s - pit_in_s) * 1000).clip(lower=0)

    return laps.reset_index(drop=True)


def extract_weather_data(session: fastf1.core.Session, year: int, round_number: int) -> pd.DataFrame:
    """Extract weather summary statistics from a race session.

    Args:
        session: A loaded FastF1 race Session.
        year: Season year.
        round_number: Race round.

    Returns:
        Single-row DataFrame with weather aggregates for the race.

    Notes:
        WHY aggregate to one row: weather changes throughout a race but we want
        a single race-level feature.  We capture both mean and max rainfall
        to distinguish 'light drizzle all race' from 'one downpour' scenarios.
    """
    try:
        weather = session.weather_data.copy()
        if weather is None or weather.empty:
            return pd.DataFrame()

        row = {
            "Year": year,
            "Round": round_number,
            "EventName": session.event["EventName"],
            "AirTempMean": weather["AirTemp"].mean(),
            "TrackTempMean": weather["TrackTemp"].mean(),
            "HumidityMean": weather["Humidity"].mean(),
            "WindSpeedMean": weather["WindSpeed"].mean(),
            "RainfallAny": int(weather["Rainfall"].any()),      # binary: did it rain?
            "RainfallMax": float(weather["Rainfall"].max()),    # peak rainfall
        }
        return pd.DataFrame([row])
    except Exception as exc:
        print(f"  [WARN] Weather extraction failed: {exc}")
        return pd.DataFrame()


def extract_pit_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """Summarise pit stop performance per driver per race.

    Args:
        laps: Output of extract_lap_data() for a single race.

    Returns:
        DataFrame with one row per driver: mean pit stop duration and count.

    Notes:
        WHY pit stop performance matters: a 0.3-second faster pit stop every
        race compounds to ~7 seconds across a 22-race season — often the margin
        between winning and losing a Constructors' Championship.
    """
    if "PitStopDurationMs" not in laps.columns:
        return pd.DataFrame()

    pit_laps = laps[laps["PitStopDurationMs"] > 0].copy()
    if pit_laps.empty:
        return pd.DataFrame()

    summary = (
        pit_laps.groupby(["Year", "Round", "Driver", "Team"])["PitStopDurationMs"]
        .agg(PitStopAvgMs="mean", PitStopCount="count")
        .reset_index()
    )
    return summary


# ---------------------------------------------------------------------------
# Season-level aggregation
# ---------------------------------------------------------------------------

def process_season(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull and process all races for a full F1 season.

    Args:
        year: The season to process (e.g. 2023 or 2024).

    Returns:
        Tuple of (laps_df, weather_df) — one DataFrame per data type,
        concatenated across all rounds in the season.
    """
    print(f"\n{'='*55}")
    print(f"  Processing {year} season via FastF1 ...")
    print(f"{'='*55}")

    # Determine how many rounds the season had
    # WHY try/except: FastF1 event schedules can throw if the season isn't fully
    # catalogued yet (e.g. mid-season runs on the current year).
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        rounds = schedule["RoundNumber"].tolist()
    except Exception:
        # Fallback: standard 22–24 round seasons
        rounds = list(range(1, 24 if year >= 2023 else 23))

    all_laps: list[pd.DataFrame] = []
    all_weather: list[pd.DataFrame] = []
    all_pit_stops: list[pd.DataFrame] = []

    for rnd in rounds:
        print(f"  Round {rnd:>2} / {len(rounds)} ...", end=" ")
        session = load_race_session(year, rnd)
        if session is None:
            print("SKIP")
            continue

        laps_df = extract_lap_data(session, year, rnd)
        weather_df = extract_weather_data(session, year, rnd)
        pit_df = extract_pit_stops(laps_df)

        if not laps_df.empty:
            all_laps.append(laps_df)
        if not weather_df.empty:
            all_weather.append(weather_df)
        if not pit_df.empty:
            all_pit_stops.append(pit_df)

        print(f"OK — {len(laps_df)} laps")

    laps_combined = pd.concat(all_laps, ignore_index=True) if all_laps else pd.DataFrame()
    weather_combined = pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame()
    pit_combined = pd.concat(all_pit_stops, ignore_index=True) if all_pit_stops else pd.DataFrame()

    # Merge pit stop summaries into laps for convenience
    if not laps_combined.empty and not pit_combined.empty:
        laps_combined = laps_combined.merge(
            pit_combined, on=["Year", "Round", "Driver", "Team"], how="left"
        )

    print(f"\n[{year}] Total laps extracted : {len(laps_combined):,}")
    print(f"[{year}] Total race-weather rows: {len(weather_combined)}")

    return laps_combined, weather_combined


# ---------------------------------------------------------------------------
# Driver-race aggregation (for feature engineering)
# ---------------------------------------------------------------------------

def aggregate_to_driver_race(laps: pd.DataFrame) -> pd.DataFrame:
    """Collapse lap-level data into one row per (driver, race).

    This is the unit of analysis for our models — we predict points per
    driver per race, not per lap.

    Args:
        laps: Raw lap-level DataFrame from process_season().

    Returns:
        Aggregated DataFrame: one row per driver per round.
    """
    if laps.empty:
        return pd.DataFrame()

    # WHY accurate_only for timing stats: inaccurate laps (SC periods, VSC,
    # formation lap) inflate lap times and would bias our pace metrics.
    accurate = laps[laps["IsAccurate"].fillna(True)].copy()

    agg = accurate.groupby(["Year", "Round", "EventName", "Driver", "Team"]).agg(
        LapTimeMeanS=("LapTimeSeconds", "mean"),
        LapTimeStdS=("LapTimeSeconds", "std"),
        Sector1MeanS=("Sector1TimeSeconds", "mean"),
        Sector2MeanS=("Sector2TimeSeconds", "mean"),   # ← the "technical" sector
        Sector3MeanS=("Sector3TimeSeconds", "mean"),
        SpeedSTMax=("SpeedST", "max"),                 # speed trap — proxy for top speed
        SpeedFLMax=("SpeedFL", "max"),                 # finish line speed
        TyreLifeMax=("TyreLife", "max"),               # how long stints ran
        PitStopAvgMs=("PitStopAvgMs", "first"),
        PitStopCount=("PitStopCount", "first"),
        LapsCompleted=("LapNumber", "max"),
    ).reset_index()

    # Tyre degradation rate: std(lap time) / mean(tyre life)
    # WHY this proxy: as tyres degrade, lap times increase — variance grows.
    # Normalising by tyre life makes teams with longer stints comparable.
    agg["TyreDegRate"] = agg["LapTimeStdS"] / agg["TyreLifeMax"].replace(0, np.nan)

    return agg


# ---------------------------------------------------------------------------
# Save utilities
# ---------------------------------------------------------------------------

def save_processed(df: pd.DataFrame, filename: str) -> None:
    """Save a DataFrame to the processed data directory as CSV.

    Args:
        df: DataFrame to save.
        filename: Target filename (e.g. 'fastf1_2023.csv').
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(OUTPUT_DIR) / filename
    df.to_csv(path, index=False)
    print(f"[Save] {filename} — {len(df):,} rows → {path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run() -> None:
    """Run the full FastF1 data pull for all configured seasons.

    Pulls race lap data, weather data, and pit stop summaries for each
    season defined in SEASONS, aggregates to driver-race level, and saves
    to data/processed/.
    """
    enable_cache()

    for year in SEASONS:
        laps_df, weather_df = process_season(year)

        if laps_df.empty:
            print(f"[WARN] No lap data extracted for {year}. Skipping.")
            continue

        # Aggregate to driver-race level
        driver_race_df = aggregate_to_driver_race(laps_df)

        # Merge weather onto driver-race rows
        if not weather_df.empty:
            driver_race_df = driver_race_df.merge(
                weather_df, on=["Year", "Round", "EventName"], how="left"
            )

        save_processed(driver_race_df, f"fastf1_{year}.csv")

    print("\n[FastF1 Pull] Complete.")


if __name__ == "__main__":
    run()
