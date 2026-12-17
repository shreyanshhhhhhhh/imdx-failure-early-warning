"""Configuration, column definitions, and cost constants for IMDX failure early-warning."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DATA_PATH", BASE_DIR / "data" / "train.csv"))
ARTIFACT_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "artifacts"))
MODEL_BUNDLE_PATH = ARTIFACT_DIR / "model_bundle.joblib"
RESULTS_SUMMARY_PATH = ARTIFACT_DIR / "results_summary.json"
RESULTS_TABLE_PATH = ARTIFACT_DIR / "results_table.csv"
RELIABILITY_PLOT_PATH = ARTIFACT_DIR / "reliability_plot.png"

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")

# Cost matrix: FN = 20, FP = 2, Abstain (human review) = 4
COST_FN = float(os.getenv("COST_FN", "20.0"))
COST_FP = float(os.getenv("COST_FP", "2.0"))
COST_ABSTAIN = float(os.getenv("COST_ABSTAIN", "4.0"))

# Bayes-optimal alert threshold when probabilities are well-calibrated:
# Expected cost(ok) = 20 * p, Expected cost(alert) = 2 * (1 - p)
# Alert when 2 * (1 - p) <= 20 * p  =>  p >= 2 / (20 + 2) = 1/11
OPTIMAL_ALERT_THRESHOLD = COST_FP / (COST_FN + COST_FP)

TARGET_COL = "failed"
TIMESTAMP_COL = "job_start_ts"
ID_COL = "job_id"
GROUP_COL = "tenant_id"

# Exact 15 columns guaranteed to be present in future.csv (known at job start)
KNOWN_AT_START_COLS = [
    "job_id",
    "tenant_id",
    "file_type",
    "size_mb",
    "protocol",
    "source",
    "region",
    "job_start_ts",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

# Post-outcome columns present in train.csv that cause data leakage
LEAKY_COLS = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code",
]

CATEGORICAL_FEATURES = [
    "file_type",
    "protocol",
    "source",
    "region",
]

NUMERIC_FEATURES = [
    "size_mb",
    "log_size_mb",
    "hour_of_day",
    "day_of_week",
    "is_night_maintenance_window",
    "is_weekend",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "log_dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
    "n_chunks",
    "congestion_product",
    "high_concurrency_flag",
    "high_queue_flag",
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Human-readable labels for faithful feature explanations
FEATURE_DISPLAY_NAMES = {
    "size_mb": "file size (MB)",
    "log_size_mb": "log file size (MB)",
    "hour_of_day": "hour of day (UTC)",
    "day_of_week": "day of week",
    "is_night_maintenance_window": "02:00-04:59 UTC window",
    "is_weekend": "weekend indicator",
    "concurrent_jobs": "tenant concurrent jobs",
    "queue_depth": "system queue depth",
    "dest_latency_ms": "destination latency (ms)",
    "log_dest_latency_ms": "log destination latency",
    "chunk_size_mb": "chunk size (MB)",
    "quota_warning": "active quota warning",
    "n_chunks": "estimated chunk count (size / chunk_size)",
    "congestion_product": "concurrency x queue depth",
    "high_concurrency_flag": "high concurrency (>=16 jobs)",
    "high_queue_flag": "high queue depth (>105)",
    "file_type": "file type",
    "protocol": "transfer protocol",
    "source": "submission source",
    "region": "destination region",
}
