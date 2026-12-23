"""FastAPI REST API and Web Estimation Interface."""

import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import FeedbackRequest, PredictionInterval, PredictionResponse, PropertyFeatures
from src.config import (
    ALL_FEATURES,
    AREA_UNIT,
    BLDG_TYPE_LABELS,
    CENTRAL_AIR_OPTIONS,
    CURRENCY,
    FEATURE_BOUNDS,
    FEEDBACK_LOG_PATH,
    FIGURES_DIR,
    HOUSE_STYLE_LABELS,
    LOGS_DIR,
    METADATA_PATH,
    MODEL_PATH,
    NEIGHBORHOOD_LABELS,
    PREDICTIONS_LOG_PATH,
)
from src.monitor import compute_monitoring_summary

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Real Estate Price Prediction API",
    description=(
        "Estimates residential property prices in USD from structured features "
        "(location, area in sq ft, rooms, property type, age, and amenities). "
        "Estimates reflect historical Ames, Iowa sales (2006-2010), not formal appraisals."
    ),
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


@lru_cache(maxsize=1)
def get_model_bundle():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError(
            "Model artifacts not found. Run `python -m src.train` first."
        )
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def _append_jsonl(path: Path, payload: dict) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


@app.get("/", response_class=HTMLResponse)
def web_interface():
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    _, metadata = get_model_bundle()
    return {
        "status": "ok",
        "selected_model": metadata["selected_model"],
        "model_version": metadata["model_version"],
        "currency": CURRENCY,
        "area_unit": AREA_UNIT,
    }


@app.get("/metadata")
def model_metadata():
    pipeline, metadata = get_model_bundle()
    engineer = pipeline.named_steps["preprocessor"].named_steps["engineer"]
    return {
        "model_version": metadata["model_version"],
        "selected_model": metadata["selected_model"],
        "currency": metadata["currency"],
        "area_unit": metadata["area_unit"],
        "train_rows": metadata.get("train_rows"),
        "test_rows": metadata.get("test_rows"),
        "cv_metrics": metadata["cv_metrics"],
        "test_metrics": metadata["test_metrics"],
        "prediction_interval": metadata["prediction_interval"],
        "prediction_baseline": metadata.get("prediction_baseline"),
        "candidate_comparison": metadata.get("candidate_comparison", []),
        "global_mean_ppsf_train": round(float(getattr(engineer, "global_mean_ppsf_", 120.0)), 2),
        "feature_bounds": FEATURE_BOUNDS,
        "options": {
            "Neighborhood": NEIGHBORHOOD_LABELS,
            "BldgType": BLDG_TYPE_LABELS,
            "HouseStyle": HOUSE_STYLE_LABELS,
            "CentralAir": CENTRAL_AIR_OPTIONS,
        },
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_price(features: PropertyFeatures):
    try:
        pipeline, metadata = get_model_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    t0 = time.perf_counter()
    row = features.model_dump()
    df = pd.DataFrame([{col: row[col] for col in ALL_FEATURES}])
    pred = float(pipeline.predict(df)[0])
    pred = max(pred, 0.0)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    interval_cfg = metadata["prediction_interval"]
    low = max(round(pred * (1.0 + interval_cfg["q_low_rel"]), 2), 0.0)
    high = round(pred * (1.0 + interval_cfg["q_high_rel"]), 2)
    ppsf_est = round(pred / max(features.GrLivArea, 1.0), 2)

    engineer = pipeline.named_steps["preprocessor"].named_steps["engineer"]
    nb_map = getattr(engineer, "neighborhood_ppsf_", {})
    global_ppsf = float(getattr(engineer, "global_mean_ppsf_", 120.0))
    nb_avg_ppsf = round(float(nb_map.get(features.Neighborhood, global_ppsf)), 2)

    _append_jsonl(
        PREDICTIONS_LOG_PATH,
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": metadata["model_version"],
            "features": row,
            "estimated_price": round(pred, 2),
            "latency_ms": latency_ms,
        },
    )

    return PredictionResponse(
        estimated_price=round(pred, 2),
        currency=CURRENCY,
        area_unit=AREA_UNIT,
        price_per_sqft_estimate=ppsf_est,
        neighborhood_avg_ppsf_train=nb_avg_ppsf,
        prediction_interval=PredictionInterval(
            low=low,
            high=high,
            confidence=interval_cfg["confidence"],
            method=interval_cfg["method"],
        ),
        model_name=metadata["selected_model"],
        model_version=metadata["model_version"],
        latency_ms=latency_ms,
        disclaimer=(
            "Historical-data estimate (Ames, Iowa 2006-2010), not a formal valuation "
            "or current market transaction price."
        ),
    )


@app.post("/feedback")
def record_actual_sale(feedback: FeedbackRequest):
    _, metadata = get_model_bundle()
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": metadata["model_version"],
        **feedback.model_dump(),
    }
    _append_jsonl(FEEDBACK_LOG_PATH, payload)
    return {"status": "recorded", "abs_error_usd": round(abs(feedback.actual_price_usd - feedback.predicted_price_usd), 2)}


@app.get("/monitor")
def monitoring_status():
    return compute_monitoring_summary()
