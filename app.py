import os
from pathlib import Path
from datetime import date, time

import duckdb
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ------------------------------------------------------------
# J&J Market Express — customer wait estimator
# Model bundle must be created by Part 3(d)/Part 5 of the notebook.
# ------------------------------------------------------------

st.set_page_config(
    page_title="J&J Market Express | Wait estimate",
    page_icon="🛒",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "jj_market_express.duckdb"
LOCAL_MODEL_PATH = BASE_DIR / "wait_model_bundle.joblib"


@st.cache_resource(show_spinner="Loading the wait-time model…")
def load_model_bundle():
    """Load local model, or download it from a GitHub Release URL in Secrets."""
    model_path = LOCAL_MODEL_PATH

    model_url = None
    try:
        model_url = st.secrets.get("MODEL_URL", None)
    except Exception:
        model_url = os.getenv("MODEL_URL")

    if model_url and not model_path.exists():
        response = requests.get(model_url, stream=True, timeout=(30, 600))
        response.raise_for_status()
        temp_path = model_path.with_suffix(".download")
        with open(temp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
        temp_path.replace(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found. Put wait_model_bundle.joblib beside app.py "
            "or configure MODEL_URL in Streamlit Secrets."
        )

    return joblib.load(model_path)


@st.cache_resource
def get_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            "jj_market_express.duckdb must be in the same folder as app.py."
        )
    return duckdb.connect(str(DB_PATH), read_only=True)


@st.cache_data(show_spinner=False)
def load_store_list():
    con = get_connection()
    return con.execute(
        "SELECT store_id, store_name FROM stores ORDER BY store_name"
    ).df()


@st.cache_data(show_spinner=False)
def load_orders():
    con = get_connection()
    df = con.execute("SELECT * FROM orders").df()
    for col in [
        "placed_ts", "promised_ts", "picking_start_ts",
        "ready_ts", "pickup_ts", "cancel_ts"
    ]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def get_context(con, store_id, selected_date, selected_hour):
    """Get planned staffing and weather for the selected store/date/hour."""
    query = """
        SELECT
            s.pickers_scheduled,
            w.temp_c,
            w.precip_mm
        FROM (SELECT ?::DATE AS selected_date, ?::BIGINT AS selected_hour) x
        LEFT JOIN staffing s
          ON s.store_id = ?
         AND s.date = x.selected_date
         AND s.hour = x.selected_hour
        LEFT JOIN weather w
          ON w.date = x.selected_date
         AND w.hour = x.selected_hour
    """
    return con.execute(
        query, [selected_date, selected_hour, store_id]
    ).df().iloc[0]


def safe_median(series, fallback):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.median()) if len(values) else float(fallback)


def historical_proxy(orders, store_id, channel, now):
    """
    For a hypothetical new order, use medians from prior orders at the
    selected store/channel. If there are too few, fall back to channel history.
    """
    hist = orders[
        orders["placed_ts"].notna()
        & (orders["placed_ts"] < now)
        & orders["channel"].astype(str).str.lower().eq(channel.lower())
    ].copy()

    store_hist = hist[hist["store_id"] == store_id]
    sample = store_hist if len(store_hist) >= 5 else hist

    return {
        "n_items": safe_median(sample["n_items"], 15),
        "n_frozen": safe_median(sample["n_frozen"], 2),
        "basket_value": safe_median(sample["basket_value"], 100),
        "promise_minutes": safe_median(
            (sample["promised_ts"] - sample["placed_ts"]).dt.total_seconds() / 60,
            45 if channel.lower() == "curbside" else 35,
        ),
        "sample_size": len(sample),
        "sample_scope": "selected store and fulfilment method"
        if len(store_hist) >= 5
        else "all stores for this fulfilment method",
    }


def open_orders_at(orders, store_id, now):
    """Orders placed by the selected time that were not ready/cancelled yet."""
    df = orders[
        (orders["store_id"] == store_id)
        & orders["placed_ts"].notna()
        & (orders["placed_ts"] <= now)
    ].copy()

    ready_by_now = df["ready_ts"].notna() & (df["ready_ts"] <= now)
    cancelled_by_now = df["cancel_ts"].notna() & (df["cancel_ts"] <= now)
    return df[~ready_by_now & ~cancelled_by_now].copy()


st.title("🛒 J&J Market Express")
st.subheader("Check your estimated pickup wait")
st.write(
    "Choose a store, date, time and fulfilment method to see the current "
    "open-order workload and an estimated wait range."
)

try:
    con = get_connection()
    bundle = load_model_bundle()
    stores = load_store_list()
    orders = load_orders()
except Exception as exc:
    st.error(f"Could not load the app data or model: {exc}")
    st.stop()

if stores.empty or orders.empty:
    st.error("The database does not contain the required store/order records.")
    st.stop()

with st.sidebar:
    st.header("Order details")
    store_names = stores["store_name"].tolist()
    selected_store_name = st.selectbox("Store", store_names)
    selected_store_id = stores.loc[
        stores["store_name"] == selected_store_name, "store_id"
    ].iloc[0]

    default_date = date(2026, 10, 10)
    selected_date = st.date_input("Date", value=default_date)
    selected_time = st.time_input("Time", value=time(19, 0), step=900)
    channel = st.selectbox("Fulfilment method", ["curbside", "courier"])

now = pd.Timestamp.combine(selected_date, selected_time)
open_now = open_orders_at(orders, selected_store_id, now)

# Workload summary
col1, col2, col3 = st.columns(3)
col1.metric("Open orders", f"{len(open_now):,}")
overdue_count = 0
if len(open_now) and "promised_ts" in open_now:
    overdue_count = int((open_now["promised_ts"] < now).fillna(False).sum())
col2.metric("Overdue orders", f"{overdue_count:,}")
col3.metric("Snapshot time", now.strftime("%b %d, %Y · %I:%M %p"))

st.markdown("### Current workload")
if open_now.empty:
    st.info("There are no open orders for this store at the selected time.")
else:
    # Open backlog by the time orders were placed (15-minute intervals).
    open_now["placed_interval"] = open_now["placed_ts"].dt.floor("15min")
    workload = (
        open_now.groupby("placed_interval")
        .size()
        .rename("Open orders")
        .reset_index()
        .sort_values("placed_interval")
    )
    st.bar_chart(workload.set_index("placed_interval")["Open orders"])
    display_cols = [
        c for c in ["order_id", "placed_ts", "promised_ts", "picking_start_ts"]
        if c in open_now.columns
    ]
    with st.expander("View open orders"):
        st.dataframe(
            open_now[display_cols].sort_values("promised_ts", na_position="last"),
            use_container_width=True,
            hide_index=True,
        )

# Build exactly the feature columns stored in the trained model bundle.
features = bundle["features"]
proxy = historical_proxy(orders, selected_store_id, channel, now)
context = get_context(con, selected_store_id, selected_date, now.hour)

feature_values = {
    "elapsed_minutes": 0.0,
    "minutes_to_promise": proxy["promise_minutes"],
    "store_id": selected_store_id,
    "channel": channel,
    "n_items": proxy["n_items"],
    "n_frozen": proxy["n_frozen"],
    "basket_value": proxy["basket_value"],
    "picking_started": 0,
    "pickers_scheduled": context["pickers_scheduled"],
    "temp_c": context["temp_c"],
    "precip_mm": context["precip_mm"],
}
input_row = pd.DataFrame([{col: feature_values.get(col, np.nan) for col in features}])

try:
    estimate = float(bundle["model"].predict(input_row)[0])
    lower = max(0.0, estimate + float(bundle["resid_low"]))
    upper = max(lower, estimate + float(bundle["resid_high"]))
except Exception as exc:
    st.error(
        "The model could not generate a prediction. Check that the model bundle "
        f"was created by the current notebook and that package versions match. Details: {exc}"
    )
    st.stop()

st.markdown("### Estimated wait for a new order")
p1, p2 = st.columns(2)
p1.metric("Estimated pickup wait", f"{lower:.0f}–{upper:.0f} min")
p2.metric("Model point estimate", f"{estimate:.0f} min")

st.caption(
    "The model uses historical order characteristics as proxies for a new order "
    f"({proxy['sample_scope']}; n={proxy['sample_size']}). "
    "The interval is based on historical test-set residuals. This is an estimate, "
    "not a guaranteed pickup time. Actual waits may vary."
)

with st.expander("How this estimate is generated"):
    st.write(
        "The model uses elapsed time, time remaining to the promised time, store, "
        "fulfilment method, typical basket characteristics, picking status, "
        "scheduled pickers and weather. For a new order, basket characteristics "
        "are represented by historical medians because the customer has not "
        "entered a basket in this prototype."
    )
    st.write(
        "Missing staffing or weather observations are passed as missing values "
        "and handled by the model's fitted preprocessing pipeline."
    )

st.divider()
st.caption("J&J Market Express | BUSADMIN O712 — Assignment 4 prototype")
