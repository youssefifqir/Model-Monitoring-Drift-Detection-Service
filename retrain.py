"""Retrain the model when drift has been flagged, evaluate the challenger
against a holdout set, and only promote it if it performs at least as well
as the current production model.

Versions are saved as model_v{n}.pkl with a manifest.json tracking version,
training date, and eval metrics (this is the audit trail for the CV story).
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from db import get_conn

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
TARGET_COL = "default_payment_next_month"
MANIFEST_PATH = MODEL_DIR / "manifest.json"


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST_PATH.read_text())


def latest_retrain_needed() -> tuple[bool, int | None]:
    conn = get_conn()
    row = conn.execute(
        "SELECT id, retrain_needed FROM drift_reports ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row is None:
        return False, None
    return bool(row["retrain_needed"]), row["id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="retrain even if no drift flag is set")
    args = parser.parse_args()

    needed, drift_id = latest_retrain_needed()
    if not needed and not args.force:
        print("No retrain_needed flag set on the latest drift report. Use --force to retrain anyway.")
        return

    manifest = load_manifest()
    active = next(m for m in manifest if m.get("active"))
    old_version, old_auc = active["version"], active["roc_auc"]

    df = pd.read_csv(DATA_DIR / "credit_card_default.csv")
    feature_cols = active["feature_cols"]

    # Fresh split simulates "latest logged data" becoming available; a different
    # random_state stands in for the newly accumulated production traffic.
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df[TARGET_COL], test_size=0.2, random_state=7, stratify=df[TARGET_COL]
    )

    challenger = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=7, n_jobs=-1)
    challenger.fit(X_train, y_train)

    preds = challenger.predict(X_test)
    proba = challenger.predict_proba(X_test)[:, 1]
    new_acc = accuracy_score(y_test, preds)
    new_auc = roc_auc_score(y_test, proba)

    promote = bool(new_auc >= old_auc)
    new_version = max(m["version"] for m in manifest) + 1

    print(f"Challenger v{new_version}: acc={new_acc:.4f} auc={new_auc:.4f} | "
          f"Current v{old_version}: auc={old_auc:.4f} -> promote={promote}")

    model_path = MODEL_DIR / f"model_v{new_version}.pkl"
    joblib.dump({"model": challenger, "feature_cols": feature_cols}, model_path)

    entry = {
        "version": new_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": new_acc,
        "roc_auc": new_auc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_cols": feature_cols,
        "active": promote,
        "triggered_by_drift_id": drift_id,
    }
    if promote:
        for m in manifest:
            m["active"] = False
    manifest.append(entry)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    conn = get_conn()
    conn.execute(
        "INSERT INTO retrain_events (timestamp, triggered_by_drift_id, old_version, new_version, "
        "old_auc, new_auc, promoted) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), drift_id, old_version, new_version,
         old_auc, new_auc, int(promote)),
    )
    if needed:
        conn.execute("UPDATE drift_reports SET retrain_needed = 0 WHERE id = ?", (drift_id,))
    conn.commit()
    conn.close()

    if promote:
        print(f"Promoted model_v{new_version} to production. "
              f"Call POST /reload_model on the API to pick it up.")
    else:
        print(f"Challenger did not beat production (v{old_version}, auc={old_auc:.4f}). Kept current model.")


if __name__ == "__main__":
    main()
