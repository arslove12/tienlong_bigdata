import streamlit as st
import pandas as pd
import plotly.express as px
import time
import os

# =========================
# CONFIG UI
# =========================
st.set_page_config(
    page_title="Taxi Fare Dashboard",
    layout="wide"
)

st.markdown("""
<style>
body {background-color: #0E1117; color: white;}
.block-container {padding-top: 2rem;}
</style>
""", unsafe_allow_html=True)

st.title("🚕 Real-time Taxi Fare Monitoring Dashboard")

REFRESH_INTERVAL = 2


# =========================
# SAFE LOAD DATA
# =========================
@st.cache_data(ttl=1)
def load_data():
    try:
        if not os.path.exists("anomalies_output.csv"):
            return pd.DataFrame()
        return pd.read_csv("anomalies_output.csv")
    except:
        return pd.DataFrame()


@st.cache_data(ttl=1)
def load_metrics():
    try:
        if not os.path.exists("metrics.csv"):
            return pd.DataFrame()
        return pd.read_csv("metrics.csv")
    except:
        return pd.DataFrame()


df = load_data()
metrics_df = load_metrics()

if df.empty:
    st.warning("⚠️ No data yet. Run streaming script first.")
    st.stop()


# =========================
# KPI SECTION
# =========================
st.subheader("⚡ Real-time Streaming Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🚨 Total Anomalies", len(df))

with col2:
    st.metric("💰 Avg Fare", f"{df['fare_amount'].mean():.2f}")

with col3:
    st.metric("📏 Avg Distance", f"{df['trip_distance'].mean():.2f}")

# ✅ SAFE THROUGHPUT
if not metrics_df.empty and len(metrics_df) > 1:
    total_rows = metrics_df["rows"].sum()
    total_time = metrics_df["timestamp"].max() - metrics_df["timestamp"].min()
    throughput = total_rows / total_time if total_time > 0 else 0
else:
    throughput = 0

with col4:
    st.metric("⚡ Throughput", f"{throughput:.2f} rows/s")

st.divider()


# =========================
# STREAMING CHARTS
# =========================
if not metrics_df.empty:

    metrics_df = metrics_df.copy()

    colA, colB = st.columns(2)

    # ---- Total anomalies
    with colA:
        st.subheader("📈 Total Anomalies Over Time")
        fig1 = px.line(metrics_df, x="batch_id", y="total_anomalies")
        st.plotly_chart(fig1, use_container_width=True)

    # ---- Anomalies per batch
    with colB:
        st.subheader("🚨 Anomalies per Batch")
        fig2 = px.bar(metrics_df, x="batch_id", y="anomalies")
        st.plotly_chart(fig2, use_container_width=True)

    # ---- Throughput per batch
    st.subheader("⚡ Throughput per Batch")
    metrics_df["throughput"] = metrics_df["rows"]

    fig3 = px.line(metrics_df, x="batch_id", y="throughput")
    st.plotly_chart(fig3, use_container_width=True)

st.divider()


# =========================
# HISTOGRAM
# =========================
st.subheader("📊 Fare Distribution")

fig4 = px.histogram(df, x="fare_amount", nbins=50)
st.plotly_chart(fig4, use_container_width=True)


# =========================
# SCATTER
# =========================
st.subheader("📈 Fare vs Distance")

fig5 = px.scatter(
    df,
    x="trip_distance",
    y="fare_amount",
    opacity=0.6
)
st.plotly_chart(fig5, use_container_width=True)


# =========================
# TIME SERIES
# =========================
st.subheader("⏱️ Anomalies Over Time")

if "pickup_datetime" in df.columns:
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df_time = df.dropna(subset=["pickup_datetime"])

    if not df_time.empty:
        trend = df_time.set_index("pickup_datetime").resample("1min").size()
        st.line_chart(trend, use_container_width=True)


# =========================
# PIE CHART
# =========================
st.subheader("🧠 Anomaly Types")

if "anomaly_reason" in df.columns:
    df_reason = df.dropna(subset=["anomaly_reason"])

    if not df_reason.empty:
        fig6 = px.pie(df_reason, names="anomaly_reason")
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("No anomaly types available yet")
else:
    st.info("Column 'anomaly_reason' not found")

# =========================
# TABLE
# =========================
st.subheader("📋 Latest Anomalies")
st.write(df.columns)
st.write(df["anomaly_reason"].value_counts() if "anomaly_reason" in df.columns else "NO COLUMN")
st.dataframe(
    df.tail(50),
    use_container_width=True,
    height=300
)


# =========================
# AUTO REFRESH
# =========================
time.sleep(REFRESH_INTERVAL)
st.rerun()