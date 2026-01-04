import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import base64


# PAGE CONFIG + GLOBAL STYLE
st.set_page_config(
    page_title="Toronto Bike-Share Forecast",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_img_as_base64(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


def inject_global_css(image_path: str = "bike_background.jpg"):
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

    div.block-container {{
        background: rgba(0, 0, 0, 0.7);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 2.5rem 3rem;
        color: #f5f5f5;
    }}

    section[data-testid="stSidebar"] > div {{
        background: rgba(0, 0, 0, 0.92);
        color: #ffffff;
    }}

    h1, h2, h3 {{
        color: #ffffff;
        font-weight: 700;
    }}

    div[data-testid="metric-container"] {{
        background: rgba(15, 15, 15, 0.85);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        box-shadow: 0 0 12px rgba(0, 0, 0, 0.55);
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# 1. Load cleaned dataset
@st.cache_data
def load_data():
    df = pd.read_csv("bike_clean_aug2024.csv", parse_dates=["start_time"])
    return df


# 2. Daily ridership
def compute_daily_ridership(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["date"] = temp["start_time"].dt.date
    daily = temp.groupby("date")["trip_id"].count().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily.rename(columns={"trip_id": "daily_trips"}, inplace=True)
    daily = daily.sort_values("date")
    daily["t"] = range(len(daily))  # time index
    return daily



# 3. Fit linear trend model
def fit_trend_forecast(daily_df: pd.DataFrame):
    X = daily_df["t"].values.reshape(-1, 1)
    y = daily_df["daily_trips"].values

    model = LinearRegression()
    model.fit(X, y)

    daily_df["trend_pred"] = model.predict(X)
    return daily_df, model



# 4. Forecast next days
def forecast_next_days(model, last_t, last_date, n_days=7) -> pd.DataFrame:
    future_t = np.arange(last_t + 1, last_t + 1 + n_days).reshape(-1, 1)
    future_pred = model.predict(future_t)

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=n_days,
    )

    return pd.DataFrame(
        {
            "date": future_dates,
            "predicted_trips": future_pred,
        }
    )



# 5. Streamlit app
def main():
    inject_global_css("bike_background.jpg")

    st.title("📈 Toronto Bike-Share – Forecasting Dashboard")

    st.write(
        "This dashboard uses a simple **linear trend model** on daily trips "
        "to forecast bike demand for upcoming days (– Predictive Demand Indicator)."
    )

    df = load_data()

    # Compute daily and trend
    daily = compute_daily_ridership(df)
    daily_trend, model = fit_trend_forecast(daily)

    # Sidebar
    st.sidebar.header("Forecast Settings")
    horizon = st.sidebar.slider("Forecast horizon (days)", 3, 14, 7)

    # Forecast
    last_t = int(daily_trend["t"].max())
    last_date = daily_trend["date"].max()
    forecast_df = forecast_next_days(model, last_t, last_date, horizon)

    # Plot
    st.subheader("Daily Ridership Forecast")
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        daily_trend["date"],
        daily_trend["daily_trips"],
        label="Actual",
        color="deepskyblue",
    )
    ax.plot(
        daily_trend["date"],
        daily_trend["trend_pred"],
        label="Trend",
        color="orange",
    )
    ax.plot(
        forecast_df["date"],
        forecast_df["predicted_trips"],
        "--o",
        label="Forecast",
        color="lime",
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Trips")
    ax.set_title("Daily Ridership Forecast")
    ax.legend()
    fig.autofmt_xdate()

    st.pyplot(fig)

    # Key Metrics
    st.subheader(f"Forecast Summary ({horizon} days)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg", f"{forecast_df['predicted_trips'].mean():,.0f}")
    c2.metric("Min", f"{forecast_df['predicted_trips'].min():,.0f}")
    c3.metric("Max", f"{forecast_df['predicted_trips'].max():,.0f}")

    with st.expander("Forecast Table"):
        st.dataframe(forecast_df)


if __name__ == "__main__":
    main()
