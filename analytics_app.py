import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64


# PAGE CONFIG + GLOBAL STYLE
st.set_page_config(
    page_title="Toronto Bike-Share Analytics",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_img_as_base64(path: str) -> str:
    """Read an image file and return base64 string for CSS."""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        # Fallback: no background, but don't crash the app
        return ""


def inject_global_css(image_path: str = "bike_background.jpg"):
    """Inject background + theming CSS into the Streamlit app."""
    img_b64 = _get_img_as_base64(image_path)

    bg_block = ""
    if img_b64:
        bg_block = f"""
        .stApp {{
            background: url("data:image/jpg;base64,{img_b64}") no-repeat center center fixed;
            background-size: cover;
        }}
        """

    css = f"""
    <style>
    {bg_block}

    /* Glass card effect for main content */
    div.block-container {{
        background: rgba(0, 0, 0, 0.68);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 2.5rem 3rem;
        color: #f5f5f5;
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] > div {{
        background: rgba(0, 0, 0, 0.92);
        color: #ffffff;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: #ffffff;
    }}

    /* Headings */
    h1, h2, h3, h4 {{
        color: #fdfdfd;
        font-weight: 700;
    }}

    /* Make dataframes slightly translucent */
    .stDataFrame, .stTable {{
        background-color: rgba(17, 17, 17, 0.9) !important;
        border-radius: 10px !important;
    }}

    /* Metrics / chips */
    div[data-testid="metric-container"] {{
        background: rgba(15, 15, 15, 0.85);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        box-shadow: 0 0 12px rgba(0, 0, 0, 0.55);
    }}

    /* Tabs */
    button[role="tab"] {{
        background: rgba(0, 0, 0, 0.4);
        color: #f5f5f5;
    }}
    button[role="tab"][aria-selected="true"] {{
        background: #ff8c00;
        color: #000000;
        font-weight: 700;
    }}

    /* Plots: keep background dark for consistency */
    .stPlotlyChart, .stAltairChart, .stPyplot {{
        background-color: transparent !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# 1. LOAD CLEANED DATA
@st.cache_data
def load_data():
    # cleaned CSV from Sprint 1
    df = pd.read_csv("bike_clean_aug2024.csv", parse_dates=["start_time"])
    return df



# US13 – GLOBAL FILTERS
def apply_filters(df: pd.DataFrame, date_range, stations, user_types):
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])

    # Date filter
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range

    temp = temp[
        (temp["start_time"].dt.date >= start_date)
        & (temp["start_time"].dt.date <= end_date)
    ]

    # Station filter (start or end)
    if stations:
        temp = temp[
            temp["start_station"].isin(stations)
            | temp["end_station"].isin(stations)
        ]

    # User type filter
    if user_types:
        temp = temp[temp["user_type"].isin(user_types)]

    return temp


# DAILY TRIPS (US12, US11, US15)
def compute_daily_trips(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["date"] = pd.to_datetime(temp["start_time"]).dt.date
    daily = temp.groupby("date")["trip_id"].count().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily.rename(columns={"trip_id": "daily_trips"}, inplace=True)
    daily = daily.sort_values("date")
    return daily



# US05 – WEEKEND vs WEEKDAY
def compute_weekday_weekend_stats(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])

    temp["day_of_week"] = temp["start_time"].dt.dayofweek  # 0=Mon, 6=Sun
    temp["is_weekend"] = np.where(temp["day_of_week"] >= 5, "Weekend", "Weekday")

    grouped = temp.groupby("is_weekend").agg(
        trip_count=("trip_id", "count"),
        avg_duration_min=("trip_duration_min", "mean"),
    )

    return grouped


def plot_weekday_weekend_trips(stats_df: pd.DataFrame):
    fig, ax = plt.subplots()
    ax.bar(stats_df.index, stats_df["trip_count"])
    ax.set_xlabel("Day Type")
    ax.set_ylabel("Number of Trips")
    ax.set_title("Trips: Weekend vs Weekday")
    fig.tight_layout()
    return fig


def plot_weekday_weekend_duration(stats_df: pd.DataFrame):
    fig, ax = plt.subplots()
    ax.bar(stats_df.index, stats_df["avg_duration_min"])
    ax.set_xlabel("Day Type")
    ax.set_ylabel("Average Trip Duration (min)")
    ax.set_title("Average Trip Duration: Weekend vs Weekday")
    fig.tight_layout()
    return fig



# US07 – MONTHLY RIDERSHIP TRENDS
# (Dataset currently covers one month, but logic is general)
def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["start_time"] = pd.to_datetime(temp["start_time"], errors="coerce")
    temp = temp.dropna(subset=["start_time"])

    temp["year_month"] = temp["start_time"].dt.to_period("M")
    monthly = temp.groupby("year_month")["trip_id"].count().reset_index()
    monthly["year_month"] = monthly["year_month"].dt.to_timestamp()
    monthly.rename(columns={"trip_id": "trip_count"}, inplace=True)
    monthly["pct_change"] = monthly["trip_count"].pct_change() * 100

    return monthly


def plot_monthly_trends(monthly_df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(8, 4))

    ax1.plot(monthly_df["year_month"], monthly_df["trip_count"], marker="o")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Trips")
    ax1.set_title("Monthly Ridership Trends")

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig



# US08 – USER TYPE ANALYSIS
def compute_user_type_stats(df: pd.DataFrame) -> pd.DataFrame:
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

    user_stats = grouped.join(peak_hours)
    return user_stats


def plot_user_type_trips(user_stats: pd.DataFrame):
    fig, ax = plt.subplots()
    ax.bar(user_stats.index, user_stats["trip_count"])
    ax.set_xlabel("User Type")
    ax.set_ylabel("Number of Trips")
    ax.set_title("Trips: Member vs Casual Riders")
    plt.xticks(rotation=15)
    fig.tight_layout()
    return fig


def plot_user_type_duration(user_stats: pd.DataFrame):
    fig, ax = plt.subplots()
    ax.bar(user_stats.index, user_stats["avg_duration_min"])
    ax.set_xlabel("User Type")
    ax.set_ylabel("Average Trip Duration (min)")
    ax.set_title("Average Trip Duration by User Type")
    plt.xticks(rotation=15)
    fig.tight_layout()
    return fig


def plot_user_type_peak(user_stats: pd.DataFrame):
    fig, ax = plt.subplots()
    ax.bar(user_stats.index, user_stats["peak_hour"])
    ax.set_xlabel("User Type")
    ax.set_ylabel("Peak Hour of Day")
    ax.set_title("Peak Usage Hour by User Type")
    plt.xticks(rotation=15)
    fig.tight_layout()
    return fig



# US09 – STATION UTILIZATION (INFLOW / OUTFLOW)
def compute_station_utilization(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    temp = df.copy()

    outflow = temp["start_station"].value_counts().rename("outflow")
    inflow = temp["end_station"].value_counts().rename("inflow")

    util = pd.concat([inflow, outflow], axis=1).fillna(0)
    util["net_flow"] = util["inflow"] - util["outflow"]
    util["total_trips"] = util["inflow"] + util["outflow"]
    util = util.sort_values("total_trips", ascending=False).head(top_n)
    util.index.name = "station"

    return util


def plot_station_utilization(util_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(util_df.index, util_df["net_flow"])
    ax.set_xlabel("Net Flow (Inflow - Outflow)")
    ax.set_ylabel("Station")
    ax.set_title("Station Utilization (Net Flow)")
    plt.tight_layout()
    return fig



# US06 – AVERAGE TRIP DISTANCE BY STATION PAIR
# (Using synthetic coordinates)
@st.cache_data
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


def add_station_coords(df: pd.DataFrame, station_coords: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()

    temp = temp.merge(
        station_coords.rename(
            columns={"station_name": "start_station", "lat": "start_lat", "lon": "start_lon"}
        ),
        on="start_station",
        how="left",
    )

    temp = temp.merge(
        station_coords.rename(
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


def compute_route_distances(df_geo: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    temp = df_geo.copy()

    # Remove loops (start == end)
    temp = temp[temp["start_station"] != temp["end_station"]]

    temp["distance_km"] = haversine_km(
        temp["start_lat"],
        temp["start_lon"],
        temp["end_lat"],
        temp["end_lon"],
    )

    temp["route"] = temp["start_station"] + " → " + temp["end_station"]

    route_stats = (
        temp.groupby("route")
        .agg(
            trip_count=("trip_id", "count"),
            avg_distance_km=("distance_km", "mean"),
        )
        .sort_values("trip_count", ascending=False)
        .head(top_n)
    )

    return route_stats


def plot_top_routes(route_stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(route_stats.index, route_stats["avg_distance_km"])
    ax.set_xlabel("Average Distance (km)")
    ax.set_ylabel("Route")
    ax.set_title("Top Routes by Average Distance (Synthetic Geo)")
    plt.tight_layout()
    return fig



# US11 – WEATHER IMPACT (Synthetic Weather)
def generate_synthetic_weather_for_dates(dates: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    n = len(dates)
    np.random.seed(42)

    base_temp = 24 + np.sin(np.linspace(0, 3.14, n)) * 3
    temp_c = base_temp + np.random.normal(0, 1.2, n)

    rain_flag = np.random.choice([0, 1], size=n, p=[0.8, 0.2])
    precip_mm = rain_flag * np.random.uniform(0.5, 12.0, n)

    weather_df = pd.DataFrame(
        {
            "date": dates,
            "temp_c": temp_c.round(2),
            "precipitation_mm": precip_mm.round(2),
        }
    )

    return weather_df


def plot_temp_vs_trips(merged: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(merged["temp_c"], merged["daily_trips"])
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Daily Trips")
    ax.set_title("Temperature vs Daily Trips")
    fig.tight_layout()
    return fig


def plot_precip_vs_trips(merged: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(merged["precipitation_mm"], merged["daily_trips"])
    ax.set_xlabel("Precipitation (mm)")
    ax.set_ylabel("Daily Trips")
    ax.set_title("Precipitation vs Daily Trips")
    fig.tight_layout()
    return fig



# US12 – OUTLIER DETECTION (IQR)
def detect_outliers_iqr(daily_df: pd.DataFrame, k: float = 1.5):
    q1 = daily_df["daily_trips"].quantile(0.25)
    q3 = daily_df["daily_trips"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - k * iqr
    upper = q3 + k * iqr

    daily = daily_df.copy()
    daily["is_outlier"] = (daily["daily_trips"] < lower) | (daily["daily_trips"] > upper)

    thresholds = {"q1": q1, "q3": q3, "lower": lower, "upper": upper}
    return daily, thresholds


def plot_outliers(daily_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_df["date"], daily_df["daily_trips"], label="Daily Trips", color="blue")

    outliers = daily_df[daily_df["is_outlier"]]
    if not outliers.empty:
        ax.scatter(
            outliers["date"],
            outliers["daily_trips"],
            color="red",
            label="Outliers",
            zorder=5,
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Trips")
    ax.set_title("Daily Trips with Outliers (IQR)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# US15 – AUTOMATED SUMMARY REPORT
def generate_summary_report(
    df: pd.DataFrame,
    weekend_stats: pd.DataFrame,
    user_stats: pd.DataFrame,
    daily_out: pd.DataFrame,
    monthly: pd.DataFrame,
    station_util: pd.DataFrame,
) -> str:
    total_trips = len(df)
    avg_duration = df["trip_duration_min"].mean()

    weekend_trips = (
        weekend_stats.loc["Weekend", "trip_count"]
        if "Weekend" in weekend_stats.index
        else 0
    )
    weekday_trips = (
        weekend_stats.loc["Weekday", "trip_count"]
        if "Weekday" in weekend_stats.index
        else 0
    )

    num_outliers = daily_out["is_outlier"].sum()

    top_station = station_util["total_trips"].idxmax() if not station_util.empty else "N/A"
    top_station_trips = station_util["total_trips"].max() if not station_util.empty else 0

    last_month_trips = monthly["trip_count"].iloc[-1] if not monthly.empty else 0
    last_month = (
        monthly["year_month"].dt.strftime("%Y-%m").iloc[-1]
        if not monthly.empty
        else "N/A"
    )

    lines = []
    lines.append("# Automated Summary Report – Toronto Bike-Share")
    lines.append("")
    lines.append(f"- **Total Trips (filtered):** {total_trips:,}")
    lines.append(f"- **Average Trip Duration:** {avg_duration:.2f} minutes")
    lines.append("")
    lines.append("## Weekend vs Weekday (US05)")
    lines.append(f"- Weekday Trips: {weekday_trips:,}")
    lines.append(f"- Weekend Trips: {weekend_trips:,}")
    lines.append("")
    lines.append("## User Type Analysis (US08)")
    for utype, row in user_stats.iterrows():
        lines.append(
            f"- {utype}: {row['trip_count']:,} trips, "
            f"avg duration {row['avg_duration_min']:.2f} min, "
            f"peak hour {int(row['peak_hour'])}:00"
        )
    lines.append("")
    lines.append("## Outlier Detection (US12)")
    lines.append(f"- Outlier days detected: {num_outliers}")
    lines.append("")
    lines.append("## Monthly Trend (US07)")
    lines.append(f"- Latest month ({last_month}) trips: {last_month_trips:,}")
    lines.append("")
    lines.append("## Station Utilization (US09)")
    lines.append(
        f"- Busiest station (by inflow+outflow): {top_station} ({int(top_station_trips):,} trips)"
    )
    lines.append("")
    lines.append(
        "_This report is auto-generated from the Streamlit dashboard based on current filters._"
    )

    return "\n".join(lines)


# STREAMLIT APP
def main():
    inject_global_css("bike_background.jpg")

    st.title("Toronto Bike-Share Analytics Dashboard")

    df = load_data()

    # US13 – Global Filters
    st.sidebar.header("⚙️ Global Filters")

    min_date = df["start_time"].min().date()
    max_date = df["start_time"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        (min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    all_stations = sorted(
        pd.Index(pd.unique(pd.concat([df["start_station"], df["end_station"]])))
    )
    selected_stations = st.sidebar.multiselect(
        "Stations (optional)", options=all_stations, default=[]
    )

    all_user_types = sorted(df["user_type"].dropna().unique())
    selected_user_types = st.sidebar.multiselect(
        "User Types", options=all_user_types, default=all_user_types
    )

    df_filtered = apply_filters(df, date_range, selected_stations, selected_user_types)

    st.caption(
        f"Filtered dataset: **{len(df_filtered):,} trips** "
        f"from {df_filtered['start_time'].min().date()} "
        f"to {df_filtered['start_time'].max().date()}."
    )

    # Tabs for user stories
    (
        tab_us05,
        tab_us07,
        tab_us08,
        tab_us09,
        tab_us06,
        tab_us11,
        tab_us12,
        tab_us15,
    ) = st.tabs(
        [
            "📅  Weekend vs Weekday",
            "📈  Monthly Trends",
            "👥  User Types",
            "🏙️  Utilization",
            "🗺️  Trip Distance",
            "🌦️  Weather Impact",
            "❗  Outliers",
            "🧾  Summary Report",
        ]
    )

    # ---------------- US05 ----------------
    with tab_us05:
        st.header(" – Weekend vs Weekday Comparison")

        weekend_stats = compute_weekday_weekend_stats(df_filtered)
        st.subheader("Summary Table")
        st.dataframe(weekend_stats.style.format({"avg_duration_min": "{:.2f}"}))

        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_weekday_weekend_trips(weekend_stats))
        with col2:
            st.pyplot(plot_weekday_weekend_duration(weekend_stats))

        weekend_trips = (
            weekend_stats.loc["Weekend", "trip_count"]
            if "Weekend" in weekend_stats.index
            else 0
        )
        weekday_trips = (
            weekend_stats.loc["Weekday", "trip_count"]
            if "Weekday" in weekend_stats.index
            else 0
        )

        if weekend_trips > weekday_trips:
            msg = "Weekend demand is higher than weekday demand in this filtered view."
        else:
            msg = "Weekday demand is higher than weekend demand in this filtered view."

        st.markdown(f"**Insight:** {msg}")

    # ---------------- US07 ----------------
    with tab_us07:
        st.header("– Monthly Ridership Trends")
        monthly = compute_monthly_trends(df_filtered)

        st.subheader("Monthly Trips")
        st.dataframe(
            monthly.style.format({"trip_count": "{:,.0f}", "pct_change": "{:.2f}"})
        )

        if not monthly.empty:
            st.pyplot(plot_monthly_trends(monthly))
        else:
            st.info("No monthly data available for the current filter.")

    # ---------------- US08 ----------------
    with tab_us08:
        st.header(" – User Type Analysis")

        user_stats = compute_user_type_stats(df_filtered)
        st.subheader("User Type Summary")
        st.dataframe(
            user_stats.style.format(
                {"avg_duration_min": "{:.2f}", "trip_count": "{:,.0f}"}
            )
        )

        st.pyplot(plot_user_type_trips(user_stats))
        st.pyplot(plot_user_type_duration(user_stats))
        st.pyplot(plot_user_type_peak(user_stats))

    # ---------------- US09 ----------------
    with tab_us09:
        st.header(" – Station Utilization Report")

        util_df = compute_station_utilization(df_filtered, top_n=10)
        st.subheader("Top Stations by Total Flow")
        st.dataframe(
            util_df.style.format(
                {
                    "inflow": "{:,.0f}",
                    "outflow": "{:,.0f}",
                    "total_trips": "{:,.0f}",
                    "net_flow": "{:,.0f}",
                }
            )
        )

        if not util_df.empty:
            st.pyplot(plot_station_utilization(util_df))
        else:
            st.info("No utilization data for current filters.")

    # ---------------- US06 ----------------
    with tab_us06:
        st.header(" – Average Trip Distance by Station Pair")

        if df_filtered.empty:
            st.info("No data in current filter to compute routes.")
        else:
            station_coords = generate_station_coordinates(df_filtered)
            df_geo = add_station_coords(df_filtered, station_coords)
            route_stats = compute_route_distances(df_geo, top_n=10)

            st.subheader("Top Routes (Synthetic Distance)")
            st.dataframe(
                route_stats.style.format(
                    {"trip_count": "{:,.0f}", "avg_distance_km": "{:.2f}"}
                )
            )

            if not route_stats.empty:
                st.pyplot(plot_top_routes(route_stats))
            else:
                st.info("No non-loop routes found in current filter.")

    # ---------------- US11 ----------------
    with tab_us11:
        st.header(" – Weather Impact Analysis (Synthetic)")

        daily = compute_daily_trips(df_filtered)

        if daily.empty:
            st.info("No daily data for current filters.")
        else:
            weather_df = generate_synthetic_weather_for_dates(daily["date"])
            merged = daily.merge(weather_df, on="date", how="inner")

            corr_temp = merged["daily_trips"].corr(merged["temp_c"])
            corr_precip = merged["daily_trips"].corr(merged["precipitation_mm"])

            st.subheader("Correlation")
            st.write(f"- Trips vs Temperature: **{corr_temp:.3f}**")
            st.write(f"- Trips vs Precipitation: **{corr_precip:.3f}**")

            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(plot_temp_vs_trips(merged))
            with col2:
                st.pyplot(plot_precip_vs_trips(merged))

    # ---------------- US12 ----------------
    with tab_us12:
        st.header("❗– Outlier Detection in Daily Ridership")

        daily = compute_daily_trips(df_filtered)

        st.sidebar.subheader("Outlier Settings (US12)")
        k = st.sidebar.slider("IQR Multiplier (k)", 1.0, 3.0, 1.5, 0.1)

        if daily.empty:
            st.info("No daily trips to analyze for outliers.")
        else:
            daily_out, thresholds = detect_outliers_iqr(daily, k=k)

            st.subheader("Daily Trips with Outliers")
            st.pyplot(plot_outliers(daily_out))

            num_outliers = daily_out["is_outlier"].sum()
            st.markdown(
                f"**Detected Outliers:** {num_outliers} days (k = {k:.1f}, "
                f"lower = {thresholds['lower']:.0f}, upper = {thresholds['upper']:.0f})"
            )

            with st.expander("View Daily Data"):
                st.dataframe(daily_out)

    # ---------------- US15 ----------------
    with tab_us15:
        st.header("🧾 – Automated Summary Report")

        if df_filtered.empty:
            st.info("No data for current filter. Cannot generate report.")
        else:
            weekend_stats = compute_weekday_weekend_stats(df_filtered)
            user_stats = compute_user_type_stats(df_filtered)
            daily = compute_daily_trips(df_filtered)
            daily_out, thresholds = detect_outliers_iqr(daily, k=1.5)
            monthly = compute_monthly_trends(df_filtered)
            util_df = compute_station_utilization(df_filtered, top_n=10)

            summary_text = generate_summary_report(
                df_filtered, weekend_stats, user_stats, daily_out, monthly, util_df
            )

            st.subheader("Preview")
            st.markdown(summary_text)

            st.download_button(
                label="📥 Download Summary Report (Markdown)",
                data=summary_text,
                file_name="toronto_bike_summary_report.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
