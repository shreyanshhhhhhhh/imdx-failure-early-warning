"""End-to-end tests for leakage, OOD abstain, API 422s, 1,000-row batch speed, and CLI predict."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import DATA_PATH, KNOWN_AT_START_COLS, LEAKY_COLS, MODEL_BUNDLE_PATH
from src.drift_report import analyze_drift
from src.features import engineer_features
from src.metrics import apply_decision_rule, compute_expected_cost
from src.predict import predict_file


@pytest.fixture(scope="module")
def sample_future_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, nrows=1000)
    future_df = df[KNOWN_AT_START_COLS].copy()
    # Shift dates after 30 June 2026 to simulate hidden future test format
    future_df["job_start_ts"] = (
        pd.to_datetime(future_df["job_start_ts"]) + pd.Timedelta(days=185)
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    return future_df


def test_model_bundle_exists():
    assert MODEL_BUNDLE_PATH.exists(), "Run `make run` before running tests."


def test_engineer_features_drops_leaky_and_id_columns():
    df = pd.read_csv(DATA_PATH, nrows=20)
    feats = engineer_features(df)
    for col in LEAKY_COLS + ["job_id", "tenant_id", "job_start_ts"]:
        assert col not in feats.columns


def test_cost_matrix_decision_rule():
    probs = [0.05, 0.091, 0.15, 0.50]
    import numpy as np

    dec = apply_decision_rule(np.array(probs), is_ood=np.array([False, False, False, True]))
    assert dec.tolist() == [0, 1, 1, -1]

    cost = compute_expected_cost(np.array([0, 1, 0, 1]), dec)
    # idx 0: TN(0), idx 1: TP(0), idx 2: FP(2), idx 3: abstain(4) -> total 6
    assert cost["total_cost"] == 6.0


def test_predict_cli_on_future_schema_with_unseen_values(tmp_path: Path, sample_future_df: pd.DataFrame):
    df_in = sample_future_df.head(10).copy()
    # Inject unseen tenant, unseen category, and out-of-range size
    df_in.loc[0, "tenant_id"] = "tenant_new_999"
    df_in.loc[1, "protocol"] = "ftp-legacy"
    df_in.loc[2, "size_mb"] = 999999.0

    in_csv = tmp_path / "future.csv"
    out_csv = tmp_path / "pred.csv"
    df_in.to_csv(in_csv, index=False)

    out = predict_file(in_csv, out_csv)
    assert out_csv.exists()
    assert list(out.columns) == ["job_id", "p_fail", "decision"]
    assert len(out) == 10
    assert set(out["decision"].unique()).issubset({-1, 0, 1})
    # All 3 OOD rows must be sent to human review (-1)
    assert out.loc[0, "decision"] == -1
    assert out.loc[1, "decision"] == -1
    assert out.loc[2, "decision"] == -1


def test_api_predict_single_and_reasons():
    with TestClient(app) as client:
        payload = {
            "job_id": "job_test_001",
            "tenant_id": "tenant_001",
            "file_type": "zip",
            "size_mb": 2500.0,
            "protocol": "sftp",
            "source": "api",
            "region": "eu-west-1",
            "job_start_ts": "2026-07-10 03:15:00",
            "hour_of_day": 3,
            "day_of_week": 4,
            "concurrent_jobs": 18,
            "queue_depth": 125,
            "dest_latency_ms": 290,
            "chunk_size_mb": 4,
            "quota_warning": 1,
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) >= {"p_fail", "decision", "reasons", "model_version"}
        assert 0.0 < body["p_fail"] < 1.0
        assert body["decision"] == "alert"
        assert len(body["reasons"]) == 3
        assert all("contribution" in r and "summary" in r for r in body["reasons"])


def test_api_ood_triggers_review():
    with TestClient(app) as client:
        payload = {
            "job_id": "job_ood_001",
            "tenant_id": "tenant_unseen_xyz",
            "file_type": "csv",
            "size_mb": 50.0,
            "protocol": "https",
            "source": "upload",
            "region": "us-east-1",
            "job_start_ts": "2026-07-10 12:00:00",
            "hour_of_day": 12,
            "day_of_week": 4,
            "concurrent_jobs": 2,
            "queue_depth": 20,
            "dest_latency_ms": 30,
            "chunk_size_mb": 16,
            "quota_warning": 0,
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "review"
        assert body["decision_code"] == -1
        assert body["reasons"][0]["feature"] == "ood_abstain_guard"


def test_api_bad_input_returns_422():
    with TestClient(app) as client:
        bad_payload = {
            "job_id": "job_bad",
            "tenant_id": "tenant_001",
            "file_type": "csv",
            "size_mb": -10.0,  # invalid negative size
            "protocol": "https",
            "source": "api",
            "region": "us-east-1",
            "job_start_ts": "not-a-timestamp",
            "hour_of_day": 25,  # invalid hour
            "day_of_week": 0,
            "concurrent_jobs": 1,
            "queue_depth": 10,
            "dest_latency_ms": 20,
            "chunk_size_mb": 16,
            "quota_warning": 0,
        }
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422


def test_api_batch_1000_rows_under_2_seconds(sample_future_df: pd.DataFrame):
    records = sample_future_df.to_dict(orient="records")
    with TestClient(app) as client:
        # Warmup single call so model load isn't counted in request latency
        client.get("/health")
        t0 = time.perf_counter()
        resp = client.post("/predict/batch", json={"jobs": records})
        elapsed = time.perf_counter() - t0

        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1000
        assert len(body["predictions"]) == 1000
        assert elapsed < 2.0, f"1,000-row batch took {elapsed:.3f}s (limit: 2.0s)"


def test_drift_report_detects_injected_shift():
    ref = pd.read_csv(DATA_PATH, nrows=500)[KNOWN_AT_START_COLS]
    batch = ref.copy()
    batch["size_mb"] = batch["size_mb"] * 5.0
    batch.loc[:10, "protocol"] = "ftp-new"
    report = analyze_drift(ref, batch, batch_name="shifted_test")
    assert "size_mb" in report["flagged_features"]
    assert "protocol" in report["flagged_features"]
