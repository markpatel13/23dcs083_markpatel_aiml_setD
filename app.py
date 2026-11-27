"""FastAPI service for SMS spam predictions."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from joblib import load
from pydantic import BaseModel, Field, StrictStr, field_validator
from sklearn.pipeline import Pipeline

from predict import MODEL_PATH, predict_sms


class PredictionRequest(BaseModel):
    text: StrictStr

    @field_validator("text")
    @classmethod
    def require_nonempty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("SMS input must not be empty or whitespace-only.")
        return value


class PredictionResponse(BaseModel):
    label: Literal["ham", "spam"]
    ham_probability: float = Field(ge=0, le=1)
    spam_probability: float = Field(ge=0, le=1)


app = FastAPI(
    title="SMS Spam Classifier",
    description="Classify one SMS message as ham or spam.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_model() -> Pipeline:
    try:
        return load(MODEL_PATH)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="Model is missing. Run `python train.py` before serving predictions.",
        ) from error


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    result = predict_sms(get_model(), request.text)
    return PredictionResponse(**result)
