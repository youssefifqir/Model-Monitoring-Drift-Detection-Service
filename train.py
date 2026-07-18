"""Train a baseline model on the UCI Default of Credit Card Clients dataset.

Fetches the dataset (id=350) from the UCI ML repo, trains a RandomForest
classifier, saves the model + feature schema, and writes a reference sample
(the training distribution) used later by the drift detector.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TARGET_COL = "default_payment_next_month"
MODEL_VERSION = 1

# ucimlrepo serves this dataset with generic X1..X23 column names; the UCI
# variable metadata maps them to these actual feature names (see dataset docs).
COLUMN_RENAME = {
    "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", "X4": "MARRIAGE", "X5": "AGE",
    "X6": "PAY_0", "X7": "PAY_2", "X8": "PAY_3", "X9": "PAY_4", "X10": "PAY_5", "X11": "PAY_6",
    "X12": "BILL_AMT1", "X13": "BILL_AMT2", "X14": "BILL_AMT3",
    "X15": "BILL_AMT4", "X16": "BILL_AMT5", "X17": "BILL_AMT6",
    "X18": "PAY_AMT1", "X19": "PAY_AMT2", "X20": "PAY_AMT3",
    "X21": "PAY_AMT4", "X22": "PAY_AMT5", "X23": "PAY_AMT6",
}


def load_data() -> pd.DataFrame:
    cache_path = DATA_DIR / "credit_card_default.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    dataset = fetch_ucirepo(id=350)  # Default of Credit Card Clients
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    y.columns = [TARGET_COL]
    df = pd.concat([X, y], axis=1)
    df = df.rename(columns=COLUMN_RENAME)
    df.to_csv(cache_path, index=False)
    return df


def main():
    df = load_data()
    feature_cols = [c for c in df.columns if c != TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df[TARGET_COL], test_size=0.2, random_state=42, stratify=df[TARGET_COL]
    )

    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    print(f"Test accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")

    model_path = MODEL_DIR / f"model_v{MODEL_VERSION}.pkl"
    joblib.dump({"model": clf, "feature_cols": feature_cols}, model_path)

    # Reference sample for drift detection: a slice of the TRAIN distribution,
    # feature columns only, capped for a light Evidently report.
    reference = X_train.sample(n=min(3000, len(X_train)), random_state=42).reset_index(drop=True)
    reference.to_csv(DATA_DIR / "reference_data.csv", index=False)

    manifest = {
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": acc,
        "roc_auc": auc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_cols": feature_cols,
        "active": True,
    }
    manifest_path = MODEL_DIR / "manifest.json"
    manifest_path.write_text(json.dumps([manifest], indent=2))

    print(f"Saved model -> {model_path}")
    print(f"Saved reference data -> {DATA_DIR / 'reference_data.csv'} ({len(reference)} rows)")
    print(f"Saved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
