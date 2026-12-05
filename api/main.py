"""FastAPI service exposing the fraud detection model.

Run locally:
    uvicorn api.main:app --reload

Run in Docker: see api/Dockerfile / docker-compose.yml
"""

from contextlib import asynccontextmanager
from typing import Literal

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from fraud_detection.scoring import model_info, prepare_model, score_batch, score_one

MODEL_PATH = "models/fraud_model.pkl"
COLUMNS_PATH = "models/model_columns.pkl"
MAX_BATCH = 5000

_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["model"] = prepare_model(joblib.load(MODEL_PATH))
    _state["columns"] = joblib.load(COLUMNS_PATH)
    yield
    _state.clear()


app = FastAPI(title="Fraud Risk API", version="1.1.0", lifespan=lifespan)


class TransactionRequest(BaseModel):
    step: int = Field(..., ge=1, description="Transaction time step")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(..., ge=0)
    sender_balance: float = Field(..., ge=0, description="Sender balance before the transaction")
    receiver_balance: float = Field(..., ge=0, description="Receiver balance before the transaction")


class TransactionResponse(BaseModel):
    fraud_probability: float
    risk_score: float
    risk_level: Literal["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
    reasons: list[str]
    features: dict[str, float]


class BatchRequest(BaseModel):
    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    results: list[TransactionResponse]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.get("/model-info")
def get_model_info():
    return model_info(_state["model"], _state["columns"])


@app.post("/predict", response_model=TransactionResponse)
def predict(tx: TransactionRequest):
    return score_one(_state["model"], _state["columns"], tx.model_dump())


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    rows = [tx.model_dump() for tx in batch.transactions]
    return {"results": score_batch(_state["model"], _state["columns"], rows)}
