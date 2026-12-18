from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR
from src.explain import create_explainer, explain_transaction


class TransactionInput(BaseModel):
    Time: float = Field(..., ge=0)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0)


class RiskFactor(BaseModel):
    feature: str
    shap_value: float


class PredictionResponse(BaseModel):
    fraud_probability: float
    threshold: float
    is_fraud: bool
    decision: str
    top_risk_factors: list[RiskFactor]


artifacts = {}


def load_artifacts() -> dict:
    bundle_path = MODELS_DIR / "fraud_model.joblib"
    bundle = joblib.load(bundle_path)
    explainer = create_explainer(bundle["pipeline"])
    return {
        "pipeline": bundle["pipeline"],
        "threshold": bundle["threshold"],
        "feature_names": bundle["feature_names"],
        "explainer": explainer,
    }


def determine_decision(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "BLOCK"
    if probability >= threshold * 0.5:
        return "REVIEW"
    return "APPROVE"


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts.update(load_artifacts())
    yield
    artifacts.clear()


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "pipeline" in artifacts,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(transaction: TransactionInput):
    if "pipeline" not in artifacts:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded.")

    payload = transaction.model_dump()
    df = pd.DataFrame([payload])[artifacts["feature_names"]]

    pipeline = artifacts["pipeline"]
    threshold = artifacts["threshold"]
    explainer = artifacts["explainer"]

    probability = float(pipeline.predict_proba(df)[0, 1])
    is_fraud = probability >= threshold
    decision = determine_decision(probability, threshold)
    top_factors = explain_transaction(pipeline, explainer, df, top_n=3)

    return PredictionResponse(
        fraud_probability=round(probability, 4),
        threshold=round(threshold, 4),
        is_fraud=is_fraud,
        decision=decision,
        top_risk_factors=top_factors,
    )
class BatchPredictionItem(BaseModel):
    row_index: int
    fraud_probability: float
    is_fraud: bool
    decision: str


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    approved_count: int
    review_count: int
    blocked_count: int
    threshold: float
    predictions: list[BatchPredictionItem]


@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_fraud_batch(transactions: list[TransactionInput]):
    """Score a batch of credit card transactions in a single vectorized pass."""
    if "pipeline" not in artifacts:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded.")
    if not transactions:
        raise HTTPException(status_code=400, detail="Transaction list cannot be empty.")

    records = [tx.model_dump() for tx in transactions]
    df = pd.DataFrame(records)[artifacts["feature_names"]]

    pipeline = artifacts["pipeline"]
    threshold = artifacts["threshold"]
    probabilities = pipeline.predict_proba(df)[:, 1]

    predictions = []
    counts = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}

    for idx, prob in enumerate(probabilities):
        prob_float = float(prob)
        decision = determine_decision(prob_float, threshold)
        counts[decision] += 1
        predictions.append(
            BatchPredictionItem(
                row_index=idx,
                fraud_probability=round(prob_float, 4),
                is_fraud=prob_float >= threshold,
                decision=decision,
            )
        )

    return BatchPredictionResponse(
        total_transactions=len(predictions),
        approved_count=counts["APPROVE"],
        review_count=counts["REVIEW"],
        blocked_count=counts["BLOCK"],
        threshold=round(threshold, 4),
        predictions=predictions,
    )
