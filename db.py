"""SQLite helpers shared by the API, drift checker, and dashboard."""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("data") / "monitoring.db"


def get_conn() -> sqlite3.Connection:
    Path("data").mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_features TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            probability REAL NOT NULL,
            model_version INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS drift_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            drift_score REAL NOT NULL,
            n_drifted_features INTEGER NOT NULL,
            top_drifted_features TEXT NOT NULL,
            report_path TEXT NOT NULL,
            retrain_needed INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS retrain_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            triggered_by_drift_id INTEGER,
            old_version INTEGER,
            new_version INTEGER,
            old_auc REAL,
            new_auc REAL,
            promoted INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def log_prediction(features: dict, prediction: int, probability: float, model_version: int, timestamp: str):
    conn = get_conn()
    conn.execute(
        "INSERT INTO predictions (timestamp, input_features, prediction, probability, model_version) "
        "VALUES (?, ?, ?, ?, ?)",
        (timestamp, json.dumps(features), prediction, probability, model_version),
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Initialized DB at {DB_PATH}")
