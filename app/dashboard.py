"""Streamlit dashboard: prediction volume, latest drift score + top drifted
features, and retrain history. Reads directly from the SQLite DB.

Run with: streamlit run app/dashboard.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from db import get_conn  # noqa: E402

st.set_page_config(page_title="Model Monitoring Dashboard", layout="wide")
st.title("Credit Card Default — Model Monitoring")

conn = get_conn()
predictions = pd.read_sql("SELECT * FROM predictions ORDER BY id", conn)
drift_reports = pd.read_sql("SELECT * FROM drift_reports ORDER BY id", conn)
retrain_events = pd.read_sql("SELECT * FROM retrain_events ORDER BY id", conn)
conn.close()

col1, col2, col3 = st.columns(3)
col1.metric("Total predictions logged", len(predictions))
col2.metric("Drift checks run", len(drift_reports))
col3.metric("Retrain events", len(retrain_events))

st.subheader("Prediction volume over time")
if not predictions.empty:
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])
    volume = predictions.set_index("timestamp").resample("1min").size().rename("count")
    st.line_chart(volume)
else:
    st.info("No predictions logged yet. Start the API and run simulate_drift.py.")

st.subheader("Latest drift score + top drifted features")
if not drift_reports.empty:
    latest = drift_reports.iloc[-1]
    d1, d2 = st.columns(2)
    d1.metric("Latest drift share", f"{latest['drift_score']:.2f}")
    d2.metric("Retrain needed?", "Yes" if latest["retrain_needed"] else "No")

    top_features = json.loads(latest["top_drifted_features"])
    if top_features:
        scores_df = pd.DataFrame({"feature": top_features, "rank": range(len(top_features), 0, -1)})
        st.bar_chart(scores_df.set_index("feature"))
    else:
        st.write("No drifted features in the latest report.")

    with st.expander("Drift score history"):
        st.line_chart(drift_reports.set_index("timestamp")["drift_score"])
else:
    st.info("No drift reports yet. Run check_drift.py.")

st.subheader("Retrain history")
if not retrain_events.empty:
    st.dataframe(retrain_events, use_container_width=True)
else:
    st.info("No retrain events yet. Run retrain.py after drift is flagged.")
