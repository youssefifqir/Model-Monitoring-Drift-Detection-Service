"""FastAPI prediction service for the Credit Card Default model.

Every request is validated against the model's known feature schema,
scored, and logged to SQLite (timestamp, inputs, prediction, model version).
"""
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, RootModel

from db import init_db, log_prediction

MODEL_DIR = Path("models")

app = FastAPI(title="Credit Card Default Monitoring Service")

_state = {"model": None, "feature_cols": None, "version": None}


class PredictRequest(RootModel[Dict[str, float]]):
    """Arbitrary feature dict, validated against the trained schema at request time."""


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_version: int


def _load_active_model():
    import json

    manifest_path = MODEL_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("No manifest.json found — run train.py first.")
    manifest = json.loads(manifest_path.read_text())
    active = next((m for m in manifest if m.get("active")), manifest[-1])
    version = active["version"]
    bundle = joblib.load(MODEL_DIR / f"model_v{version}.pkl")
    _state["model"] = bundle["model"]
    _state["feature_cols"] = bundle["feature_cols"]
    _state["version"] = version


@app.on_event("startup")
def startup():
    init_db()
    _load_active_model()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": _state["version"],
        "n_features": len(_state["feature_cols"] or []),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    features = req.root
    feature_cols = _state["feature_cols"]
    missing = [c for c in feature_cols if c not in features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    row = [[features[c] for c in feature_cols]]
    model = _state["model"]
    pred = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])

    ts = datetime.now(timezone.utc).isoformat()
    log_prediction(
        features={c: features[c] for c in feature_cols},
        prediction=pred,
        probability=proba,
        model_version=_state["version"],
        timestamp=ts,
    )
    return PredictResponse(prediction=pred, probability=proba, model_version=_state["version"])


@app.post("/reload_model")
def reload_model():
    """Reload the active model from manifest.json (used after retrain.py promotes a new version)."""
    _load_active_model()
    return {"reloaded": True, "model_version": _state["version"]}
