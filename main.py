"""
main_pipeline.py

End-to-end pipeline for Toronto Bike-Share project.

Structure
--
1. Load raw CSV (US01)
2. Standardize + clean data (US10)
3. Save cleaned dataset -> `bike_clean_aug2024.csv`
4. Run core analytics and save summary tables for inspection:
   - Hourly usage (US02)
   - Station popularity (US03)
   - Trip duration stats (US04)
   - Weekend vs Weekday (US05)
   - Monthly trends (US07)
   - User type analysis (US08)
   - Station utilisation (US09)
   - Route distances (US06, synthetic coords)
   - Daily trips + outliers (US12)
   - Synthetic weather & correlation (US11)
"""

from pathlib import Path
import numpy as np
import pandas as pd

# CONFIG
# Change this to your actual raw file
RAW_DATA_PATH = Path("data") / "toronto_bikeshare_aug2024_raw.csv"

# Output files (clean + summaries)
CLEAN_DATA_PATH = Path("bike_clean_aug2024.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Column mapping from raw to standard names
RAW_COLS = {
    "Trip Id": "trip_id",
    "Trip  Duration": "trip_duration_sec",  
    "Start Time": "start_time",
    "End Time": "end_time",
    "Start Station Name": "start_station",
    "End Station Name": "end_station",
    "User Type": "user_type",
}

CRITICAL_COLUMNS = ["trip_id", "start_time", "end_time", "start_station", "end_station"]
MIN_DURATION_MIN = 1
MAX_DURATION_MIN = 24 * 60  # 24h



# SPRINT 1: LOADING + CLEANING
def load_and_standardize_csv(path: Path) -> pd.DataFrame:
    """Load raw CSV and standardize column names."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    df = pd.read_csv(path)

    missing = [c for c in RAW_COLS.keys() if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in raw CSV: {missing}")

    df = df.rename(columns=RAW_COLS)
    return df


def compute_trip_duration(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure `trip_duration_min` exists."""
    df = df.copy()
    if "trip_duration_sec" in df.columns:
        df["trip_duration_min"] = df["trip_duration_sec"] / 60.0
    else:
        df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
        df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")
        df["trip_duration_min"] = (
            df["end_time"] - df["start_time"]
        ).dt.total_seconds() / 60
    return df


def clean_bike_data(df: pd.DataFrame):
    """Clean dataset and return (clean_df, report_dict)."""
    original_count = len(df)
    report = {
        "original_rows": original_count,
        "missing_critical_removed": 0,
        "invalid_duration_removed": 0,
        "duplicates_removed": 0,
        "final_rows": 0,
        "percent_removed_total": 0.0,
    }

    cleaned = df.copy()

    # Drop missing critical fields
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=CRITICAL_COLUMNS)
    after = len(cleaned)
    report["missing_critical_removed"] = before - after

    # Trip duration
    cleaned = compute_trip_duration(cleaned)

    # Filter invalid durations
    before = len(cleaned)
    valid_mask = (
        cleaned["trip_duration_min"].notna()
        & (cleaned["trip_duration_min"] >= MIN_DURATION_MIN)
        & (cleaned["trip_duration_min"] <= MAX_DURATION_MIN)
    )
    cleaned = cleaned[valid_mask]
    after = len(cleaned)
    report["invalid_duration_removed"] = before - after

    # Drop duplicate trip_ids
    if "trip_id" in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=["trip_id"])
        after = len(cleaned)
        report["duplicates_removed"] = before - after

    report["final_rows"] = len(cleaned)
    removed_total = original_count - report["final_rows"]
    report["percent_removed_total"] = (
        (removed_total / original_count) * 100 if original_count > 0 else 0.0
    )

    return cleaned, report


# SPRINT 2 ANALYTICS 
def compute_hourly_usage(df: pd.DataFrame) -> pd.Series:
    """US02 – trips per hour (0–23)."""
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])
    temp["hour"] = temp["start_time"].dt.hour
    hourly = temp.groupby("hour")["trip_id"].count()
    hourly = hourly.reindex(range(24), fill_value=0)
    return hourly


def get_station_popularity(df: pd.DataFrame, top_n=10):
    """US03 – top N start & end stations."""
    top_start = df["start_station"].value_counts().head(top_n)
    top_end = df["end_station"].value_counts().head(top_n)
    return {"top_start": top_start, "top_end": top_end}


def compute_duration_stats(df: pd.DataFrame):
    """US04 – stats on trip_duration_min."""
    valid = df[
        df["trip_duration_min"].between(MIN_DURATION_MIN, MAX_DURATION_MIN)
    ]
    stats = {
        "mean": valid["trip_duration_min"].mean(),
        "median": valid["trip_duration_min"].median(),
        "std": valid["trip_duration_min"].std(),
        "count": len(valid),
    }
    return valid, stats


def compute_weekday_weekend_stats(df: pd.DataFrame) -> pd.DataFrame:
    """US05 – weekend vs weekday."""
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])
    temp["day_of_week"] = temp["start_time"].dt.dayofweek
    temp["is_weekend"] = np.where(temp["day_of_week"] >= 5, "Weekend", "Weekday")
    grouped = temp.groupby("is_weekend").agg(
        trip_count=("trip_id", "count"),
        avg_duration_min=("trip_duration_min", "mean"),
    )
    return grouped


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """US07 – monthly trips + pct change."""
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])
    temp["year_month"] = temp["start_time"].dt.to_period("M")
    monthly = temp.groupby("year_month")["trip_id"].count().reset_index()
    monthly["year_month"] = monthly["year_month"].dt.to_timestamp()
    monthly.rename(columns={"trip_id": "trip_count"}, inplace=True)
    monthly["pct_change"] = monthly["trip_count"].pct_change() * 100
    return monthly


def compute_user_type_stats(df: pd.DataFrame) -> pd.DataFrame:
    """US08 – member vs casual."""
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])
    temp["hour"] = temp["start_time"].dt.hour
    grouped = temp.groupby("user_type").agg(
        trip_count=("trip_id", "count"),
        avg_duration_min=("trip_duration_min", "mean"),
    )
    peak_hours = (
        temp.groupby("user_type")["hour"]
        .agg(lambda x: x.value_counts().idxmax())
        .rename("peak_hour")
    )
    return grouped.join(peak_hours)


def compute_station_utilization(df: pd.DataFrame, top_n=10) -> pd.DataFrame:
    """US09 – inflow/outflow/net flow by station."""
    outflow = df["start_station"].value_counts().rename("outflow")
    inflow = df["end_station"].value_counts().rename("inflow")
    util = pd.concat([inflow, outflow], axis=1).fillna(0)
    util["net_flow"] = util["inflow"] - util["outflow"]
    util["total_trips"] = util["inflow"] + util["outflow"]
    util = util.sort_values("total_trips", ascending=False).head(top_n)
    util.index.name = "station"
    return util


# US06: synthetic coordinates & route distances

def generate_station_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    stations = pd.Index(
        sorted(pd.unique(pd.concat([df["start_station"], df["end_station"]])))
    )
    np.random.seed(42)
    coords = pd.DataFrame(
        {
            "station_name": stations,
            "lat": np.random.uniform(43.63, 43.73, size=len(stations)),
            "lon": np.random.uniform(-79.42, -79.30, size=len(stations)),
        }
    )
    return coords


def add_station_coords(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp = temp.merge(
        coords.rename(
            columns={"station_name": "start_station", "lat": "start_lat", "lon": "start_lon"}
        ),
        on="start_station",
        how="left",
    )
    temp = temp.merge(
        coords.rename(
            columns={"station_name": "end_station", "lat": "end_lat", "lon": "end_lon"}
        ),
        on="end_station",
        how="left",
    )
    return temp


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def compute_route_distances(df_geo: pd.DataFrame, top_n=10) -> pd.DataFrame:
    temp = df_geo.copy()
    temp = temp[temp["start_station"] != temp["end_station"]]
    temp["distance_km"] = haversine_km(
        temp["start_lat"], temp["start_lon"], temp["end_lat"], temp["end_lon"]
    )
    temp["route"] = temp["start_station"] + " → " + temp["end_station"]
    routes = (
        temp.groupby("route")
        .agg(trip_count=("trip_id", "count"), avg_distance_km=("distance_km", "mean"))
        .sort_values("trip_count", ascending=False)
        .head(top_n)
    )
    return routes


# US11 + US12: daily trips, synthetic weather, outliers

def compute_daily_trips(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["date"] = pd.to_datetime(temp["start_time"]).dt.date
    daily = temp.groupby("date")["trip_id"].count().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily.rename(columns={"trip_id": "daily_trips"}, inplace=True)
    daily = daily.sort_values("date")
    return daily


def generate_synthetic_weather(dates: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    n = len(dates)
    np.random.seed(42)
    base_temp = 24 + np.sin(np.linspace(0, 3.14, n)) * 3
    temp_c = base_temp + np.random.normal(0, 1.2, n)
    rain_flag = np.random.choice([0, 1], size=n, p=[0.8, 0.2])
    precip_mm = rain_flag * np.random.uniform(0.5, 12.0, n)
    weather = pd.DataFrame(
        {"date": dates, "temp_c": temp_c.round(2), "precip_mm": precip_mm.round(2)}
    )
    return weather


def detect_outliers_iqr(daily_df: pd.DataFrame, k: float = 1.5):
    q1 = daily_df["daily_trips"].quantile(0.25)
    q3 = daily_df["daily_trips"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    daily = daily_df.copy()
    daily["is_outlier"] = (daily["daily_trips"] < lower) | (daily["daily_trips"] > upper)
    return daily, {"q1": q1, "q3": q3, "lower": lower, "upper": upper}



# MAIN
def main():
    print("=== Toronto Bike-Share Main Pipeline ===")

    # 1) Load raw
    print(f"Loading raw data from: {RAW_DATA_PATH}")
    df_raw = load_and_standardize_csv(RAW_DATA_PATH)
    print(f"Raw rows: {len(df_raw):,}")

    # 2) Clean
    df_clean, report = clean_bike_data(df_raw)
    print("Cleaning report:")
    for k, v in report.items():
        print(f"  - {k}: {v}")

    # 3) Save cleaned dataset for dashboards
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Cleaned data saved to: {CLEAN_DATA_PATH} ({len(df_clean):,} rows)")

    # 4) Core analytics + save summary tables
    print("Running analytics summaries...")

    # US02
    hourly = compute_hourly_usage(df_clean)
    hourly.to_csv(OUTPUT_DIR / "hourly_usage.csv")

    # US03
    station_pop = get_station_popularity(df_clean, top_n=10)
    station_pop["top_start"].to_csv(OUTPUT_DIR / "top_start_stations.csv")
    station_pop["top_end"].to_csv(OUTPUT_DIR / "top_end_stations.csv")

    # US04
    valid_dur, dur_stats = compute_duration_stats(df_clean)
    pd.Series(dur_stats).to_csv(OUTPUT_DIR / "duration_stats.csv")

    # US05
    weekend_stats = compute_weekday_weekend_stats(df_clean)
    weekend_stats.to_csv(OUTPUT_DIR / "weekend_vs_weekday.csv")

    # US07
    monthly = compute_monthly_trends(df_clean)
    monthly.to_csv(OUTPUT_DIR / "monthly_trends.csv", index=False)

    # US08
    user_stats = compute_user_type_stats(df_clean)
    user_stats.to_csv(OUTPUT_DIR / "user_type_stats.csv")

    # US09
    util = compute_station_utilization(df_clean, top_n=20)
    util.to_csv(OUTPUT_DIR / "station_utilization.csv")

    # US06
    coords = generate_station_coordinates(df_clean)
    df_geo = add_station_coords(df_clean, coords)
    routes = compute_route_distances(df_geo, top_n=20)
    routes.to_csv(OUTPUT_DIR / "route_distances.csv")

    # US11 + US12
    daily = compute_daily_trips(df_clean)
    weather = generate_synthetic_weather(daily["date"])
    merged = daily.merge(weather, on="date", how="inner")
    merged.to_csv(OUTPUT_DIR / "daily_with_weather.csv", index=False)

    daily_out, thresholds = detect_outliers_iqr(daily, k=1.5)
    daily_out.to_csv(OUTPUT_DIR / "daily_with_outliers.csv", index=False)
    pd.Series(thresholds).to_csv(OUTPUT_DIR / "outlier_thresholds.csv")

    print("Analytics tables saved in:", OUTPUT_DIR.resolve())
    print("Pipeline complete ✅")


if __name__ == "__main__":
    main()
