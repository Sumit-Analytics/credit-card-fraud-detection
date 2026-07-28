"""
app.py — FastAPI service for scoring credit card transactions for fraud risk.

Run:
    uvicorn app:app --reload --port 8000

Then visit http://127.0.0.1:8000/docs for interactive Swagger docs, or POST
to /predict (see README.md for a full example).

Requires model_artifact.joblib to exist in the same directory — produced by
running `python train_model.py` first.
"""
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "model_artifact.joblib"

# Holds the loaded model artifact; populated on startup via the lifespan handler.
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        artifact = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        raise RuntimeError(
            f"Could not find {MODEL_PATH}. Run `python train_model.py` first "
            f"to train and save the model artifact."
        )
    state["pipeline"] = artifact["pipeline"]
    state["feature_columns"] = artifact["feature_columns"]
    state["threshold"] = artifact["threshold"]
    state["metrics"] = artifact["metrics"]
    print(f"Model loaded. Serving threshold={state['threshold']:.4f}, "
          f"PR-AUC={state['metrics']['pr_auc']:.4f}")
    yield
    state.clear()


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Scores a single credit card transaction for fraud risk using a trained XGBoost model.",
    version="1.0.0",
    lifespan=lifespan,
)


class Transaction(BaseModel):
    """A single transaction. V1-V28 are PCA-transformed features from the
    original dataset; Amount and Time are raw (unscaled) values — scaling is
    handled internally by the saved pipeline."""
    Time: float = Field(..., description="Seconds elapsed since the first transaction in the dataset")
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
    Amount: float = Field(..., ge=0, description="Transaction amount")

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 406.0, "V1": -2.3122, "V2": 1.9519, "V3": -1.6098, "V4": 3.9979,
                "V5": -0.5222, "V6": -1.4265, "V7": -2.5373, "V8": 1.3916, "V9": -2.7700,
                "V10": -2.7722, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952, "V14": -4.2892,
                "V15": 0.3897, "V16": -1.1407, "V17": -2.8300, "V18": -0.0168, "V19": 0.4169,
                "V20": 0.1269, "V21": 0.5178, "V22": -0.0350, "V23": -0.4652, "V24": 0.3202,
                "V25": 0.0445, "V26": 0.1780, "V27": 0.2611, "V28": -0.1433, "Amount": 0.0
            }
        }


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold_used: float


class BatchTransactionRequest(BaseModel):
    transactions: list[Transaction]


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]


def _score(df: pd.DataFrame, threshold: Optional[float]) -> pd.Series:
    pipeline = state["pipeline"]
    feature_columns = state["feature_columns"]
    proba = pipeline.predict_proba(df[feature_columns])[:, 1]
    return proba


@app.get("/health")
def health():
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "default_threshold": state["threshold"],
        "model_metrics": state["metrics"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction, threshold: Optional[float] = None):
    """Score a single transaction. Optionally override the decision threshold
    via the `threshold` query param (default: the threshold saved at training
    time, chosen to hit a target recall — see train_model.py)."""
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    thresh = threshold if threshold is not None else state["threshold"]
    df = pd.DataFrame([transaction.model_dump()])
    proba = float(_score(df, thresh)[0])

    return PredictionResponse(
        fraud_probability=proba,
        is_fraud=proba >= thresh,
        threshold_used=thresh,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchTransactionRequest, threshold: Optional[float] = None):
    """Score multiple transactions in one call."""
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not request.transactions:
        raise HTTPException(status_code=400, detail="transactions list is empty")

    thresh = threshold if threshold is not None else state["threshold"]
    df = pd.DataFrame([t.model_dump() for t in request.transactions])
    probas = _score(df, thresh)

    results = [
        PredictionResponse(fraud_probability=float(p), is_fraud=bool(p >= thresh), threshold_used=thresh)
        for p in probas
    ]
    return BatchPredictionResponse(results=results)


@app.get("/")
def root():
    return {
        "service": "Credit Card Fraud Detection API",
        "endpoints": ["/predict", "/predict/batch", "/health", "/docs"],
    }
