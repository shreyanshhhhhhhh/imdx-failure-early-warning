"""FastAPI serving layer for IMDX failure early-warning predictions."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.config import MODEL_BUNDLE_PATH
from src.models import ModelBundle

DECISION_LABELS = {
    1: "alert",
    0: "ok",
    -1: "review",
}


class JobStartFeatures(BaseModel):
    """Strict schema for features known at job start (invalid inputs return 422)."""

    job_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    file_type: str = Field(..., min_length=1, max_length=32)
    size_mb: float = Field(..., gt=0.0)
    protocol: str = Field(..., min_length=1, max_length=32)
    source: str = Field(..., min_length=1, max_length=32)
    region: str = Field(..., min_length=1, max_length=32)
    job_start_ts: str = Field(..., min_length=10, max_length=64)
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    concurrent_jobs: int = Field(..., ge=0)
    queue_depth: int = Field(..., ge=0)
    dest_latency_ms: int = Field(..., ge=0)
    chunk_size_mb: int = Field(..., gt=0)
    quota_warning: Literal[0, 1]

    @field_validator("size_mb")
    @classmethod
    def check_finite_size(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("size_mb must be finite")
        return v

    @field_validator("job_start_ts")
    @classmethod
    def check_valid_timestamp(cls, v: str) -> str:
        try:
            pd.Timestamp(v)
        except Exception as exc:
            raise ValueError(f"Invalid job_start_ts timestamp: {v}") from exc
        return v

    @field_validator("job_id", "tenant_id", "file_type", "protocol", "source", "region")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("String field cannot be blank")
        return s


class ReasonItem(BaseModel):
    feature: str
    value: Any
    contribution: float
    direction: str
    summary: str


class PredictResponse(BaseModel):
    job_id: str
    p_fail: float
    decision: Literal["alert", "ok", "review"]
    decision_code: Literal[1, 0, -1]
    reasons: list[ReasonItem]
    model_version: str


class BatchPredictRequest(BaseModel):
    jobs: list[JobStartFeatures] = Field(..., min_length=1, max_length=5000)


class BatchPredictResponse(BaseModel):
    count: int
    model_version: str
    predictions: list[PredictResponse]


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    if not MODEL_BUNDLE_PATH.exists():
        raise RuntimeError(f"Model bundle not found at {MODEL_BUNDLE_PATH}. Run `make run` first.")
    return joblib.load(MODEL_BUNDLE_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_BUNDLE_PATH.exists():
        get_bundle()
    yield


app = FastAPI(
    title="IMDX Failure Early-Warning API",
    version="1.0.0",
    description="Predicts file-transfer failure probability at job start with calibrated probabilities, cost-optimal alerting, OOD human-review abstention, and faithful TreeSHAP reasons.",
    lifespan=lifespan,
)


def _records_to_responses(records: list[JobStartFeatures], bundle: ModelBundle) -> list[PredictResponse]:
    df = pd.DataFrame([r.model_dump() for r in records])
    out = bundle.predict_batch(df, include_reasons=True)

    responses: list[PredictResponse] = []
    for i, rec in enumerate(records):
        code = int(out["decision"][i])
        responses.append(
            PredictResponse(
                job_id=rec.job_id,
                p_fail=round(float(out["p_fail"][i]), 6),
                decision=DECISION_LABELS[code],  # type: ignore[arg-type]
                decision_code=code,  # type: ignore[arg-type]
                reasons=[ReasonItem(**r) for r in out["reasons"][i]],
                model_version=out["model_version"],
            )
        )
    return responses


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "IMDX Failure Early-Warning API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["POST /predict", "POST /predict/batch"],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    bundle_ready = MODEL_BUNDLE_PATH.exists()
    version = get_bundle().model_version if bundle_ready else "untrained"
    return {"status": "ok" if bundle_ready else "degraded", "model_version": version}


@app.post("/predict", response_model=PredictResponse)
def predict_single(job: JobStartFeatures) -> PredictResponse:
    try:
        bundle = get_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _records_to_responses([job], bundle)[0]


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    try:
        bundle = get_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    preds = _records_to_responses(payload.jobs, bundle)
    return BatchPredictResponse(
        count=len(preds),
        model_version=bundle.model_version,
        predictions=preds,
    )
