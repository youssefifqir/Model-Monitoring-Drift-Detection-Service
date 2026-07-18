"""Compare recently logged predictions against the training reference sample.

Pulls the last N rows from the `predictions` table as the "current" dataset,
runs Evidently's DataDriftPreset against reference_data.csv, saves an HTML
report + writes a summary row (drift score, top drifted features) to SQLite.
If the drift score exceeds ALERT_THRESHOLD, fires a Slack webhook (if
configured) and flags retrain_needed.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from db import get_conn

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

ALERT_THRESHOLD = 0.3  # share of drifted features that trips the alert
LOOKBACK_N = 500
SLACK_WEBHOOK_URL = os.environ.get("SLACK_WEBHOOK_URL", "")


def load_current(n: int = LOOKBACK_N) -> pd.DataFrame:
    conn = get_conn()
    rows = conn.execute(
        "SELECT input_features FROM predictions ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame()
    records = [json.loads(r["input_features"]) for r in rows]
    return pd.DataFrame(records)


def send_slack_alert(drift_score: float, top_features: list[str]):
    if not SLACK_WEBHOOK_URL:
        print(f"[ALERT] (no SLACK_WEBHOOK_URL set) drift_score={drift_score:.2f} "
              f"top_drifted_features={top_features}")
        return
    text = (
        f":rotating_light: *Data drift detected* — dataset drift share `{drift_score:.2f}` "
        f"(threshold `{ALERT_THRESHOLD}`)\nTop drifted features: {', '.join(top_features) or 'n/a'}\n"
        f"`retrain_needed` flag set. Run `python retrain.py` to retrain."
    )
    try:
        requests.post(SLACK_WEBHOOK_URL, json={"text": text}, timeout=5)
    except requests.RequestException as e:
        print(f"Slack webhook failed: {e}")


def main():
    reference = pd.read_csv(Path("data") / "reference_data.csv")
    current = load_current()

    if current.empty or len(current) < 30:
        print(f"Not enough logged predictions yet (have {len(current)}, need >=30). "
              "Run simulate_drift.py or send some /predict requests first.")
        sys.exit(0)

    # Align columns/order to the reference schema.
    current = current[reference.columns]

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    result = report.as_dict()
    dataset_drift_metric = next(
        m for m in result["metrics"] if m["metric"] == "DatasetDriftMetric"
    )
    # NB: the "drift_share" key is the *configured* threshold Evidently uses
    # internally to flag dataset-level drift (default 0.5), not the computed
    # value — the actual fraction of drifted columns is "share_of_drifted_columns".
    drift_share = dataset_drift_metric["result"]["share_of_drifted_columns"]
    n_drifted = dataset_drift_metric["result"]["number_of_drifted_columns"]

    col_drift_metric = next(
        m for m in result["metrics"] if m["metric"] == "DataDriftTable"
    )
    per_column = col_drift_metric["result"]["drift_by_columns"]
    drifted_cols = sorted(
        (c for c in per_column.values() if c["drift_detected"]),
        key=lambda c: c.get("drift_score", 0),
        reverse=True,
    )
    top_drifted = [c["column_name"] for c in drifted_cols[:5]]

    ts = datetime.now(timezone.utc)
    report_path = REPORTS_DIR / f"drift_report_{ts.strftime('%Y%m%d_%H%M%S')}.html"
    report.save_html(str(report_path))

    retrain_needed = drift_share >= ALERT_THRESHOLD

    conn = get_conn()
    conn.execute(
        "INSERT INTO drift_reports (timestamp, drift_score, n_drifted_features, "
        "top_drifted_features, report_path, retrain_needed) VALUES (?, ?, ?, ?, ?, ?)",
        (ts.isoformat(), drift_share, n_drifted, json.dumps(top_drifted), str(report_path), int(retrain_needed)),
    )
    conn.commit()
    conn.close()

    print(f"Drift share: {drift_share:.3f} | drifted columns: {n_drifted} | report: {report_path}")
    print(f"Top drifted features: {top_drifted}")

    if retrain_needed:
        print(f"Drift share {drift_share:.3f} >= threshold {ALERT_THRESHOLD} -> alerting + flagging retrain.")
        send_slack_alert(drift_share, top_drifted)
    else:
        print("No significant drift detected.")


if __name__ == "__main__":
    main()
