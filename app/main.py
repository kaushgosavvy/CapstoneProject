from contextlib import asynccontextmanager
import json
from typing import Literal

from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from app.support import REFUSAL_MSG, answer as support_answer
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ETA_MODEL_NAME = "eta_pipeline"
ETA_MODEL_VERSION = "1.0.0"
CANCEL_MODEL_NAME = "cancel_pipeline"
CANCEL_MODEL_VERSION = "1.0.0"
SUPPORT_THRESHOLD = 0.25  # Chosen in Part D Task 4

ml_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_state["eta_model"] = joblib.load("models/eta_pipeline.joblib")
    ml_state["cancel_model"] = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        ml_state["cancel_threshold"] = float(json.load(f)["threshold"])
    yield
    ml_state.clear()


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: int = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence Platform API."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": ETA_MODEL_NAME, "version": ETA_MODEL_VERSION},
            "cancel_risk": {"name": CANCEL_MODEL_NAME, "version": CANCEL_MODEL_VERSION},
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "cancel_threshold": ml_state.get("cancel_threshold"),
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    df = pd.DataFrame([req.model_dump()])
    eta_pred = float(ml_state["eta_model"].predict(df)[0])
    return {
        "eta_minutes": eta_pred,
        "model_version": ETA_MODEL_VERSION,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(req: OrderRequest):
    df = pd.DataFrame([req.model_dump()])
    prob = float(ml_state["cancel_model"].predict_proba(df)[0, 1])
    thresh = float(ml_state["cancel_threshold"])
    return {
        "cancel_probability": prob,
        "flag": bool(prob >= thresh),
        "threshold": thresh,
        "model_version": CANCEL_MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    guard_in = check_input(req.question)
    if not guard_in["allowed"]:
        return {
            "answer": guard_in["message"],
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": guard_in["action"],
                "threshold_guard": "skipped",
                "output_guard": "skipped",
            },
        }

    try:
        res = support_answer(req.question, threshold=SUPPORT_THRESHOLD)
        thresh_decision = "refused_low_similarity" if res["refused"] else "passed"
    except Exception:
        res = {"answer": REFUSAL_MSG, "refused": True, "sources": []}
        thresh_decision = "refused_index_unavailable"

    safe_answer = sanitize_output(res["answer"])
    out_decision = "sanitized" if safe_answer != res["answer"] else "clean"

    return {
        "answer": safe_answer,
        "refused": bool(res["refused"]),
        "sources": res["sources"],
        "guardrail_decisions": {
            "input_guard": guard_in["action"],
            "threshold_guard": thresh_decision,
            "output_guard": out_decision,
        },
    }