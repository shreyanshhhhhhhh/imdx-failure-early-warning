"""Feature engineering and Out-of-Distribution (OOD) abstain detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    GROUP_COL,
    KNOWN_AT_START_COLS,
    NUMERIC_FEATURES,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free features strictly from columns known at job start.

    Drops identifier, timestamp string, tenant_id (to prevent memorization across
    unseen future tenants), and any post-outcome leakage columns if present.
    """
    required_input_cols = [c for c in KNOWN_AT_START_COLS if c != "job_id"]
    missing = [c for c in required_input_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required job-start columns: {missing}")

    out = pd.DataFrame(index=df.index)

    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].astype(str).str.strip()

    size_mb = pd.to_numeric(df["size_mb"], errors="coerce").astype(float)
    chunk_size_mb = pd.to_numeric(df["chunk_size_mb"], errors="coerce").astype(float)
    hour_of_day = pd.to_numeric(df["hour_of_day"], errors="coerce").fillna(-1).astype(int)
    day_of_week = pd.to_numeric(df["day_of_week"], errors="coerce").fillna(-1).astype(int)
    concurrent_jobs = pd.to_numeric(df["concurrent_jobs"], errors="coerce").astype(float)
    queue_depth = pd.to_numeric(df["queue_depth"], errors="coerce").astype(float)
    dest_latency_ms = pd.to_numeric(df["dest_latency_ms"], errors="coerce").astype(float)
    quota_warning = pd.to_numeric(df["quota_warning"], errors="coerce").fillna(0).astype(int)

    out["size_mb"] = size_mb
    out["log_size_mb"] = np.log1p(np.clip(size_mb, a_min=0.0, a_max=None))
    out["hour_of_day"] = hour_of_day
    out["day_of_week"] = day_of_week
    out["is_night_maintenance_window"] = hour_of_day.isin([2, 3, 4]).astype(int)
    out["is_weekend"] = (day_of_week >= 5).astype(int)
    out["concurrent_jobs"] = concurrent_jobs
    out["queue_depth"] = queue_depth
    out["dest_latency_ms"] = dest_latency_ms
    out["log_dest_latency_ms"] = np.log1p(np.clip(dest_latency_ms, a_min=0.0, a_max=None))
    out["chunk_size_mb"] = chunk_size_mb
    out["quota_warning"] = quota_warning
    out["n_chunks"] = size_mb / np.clip(chunk_size_mb, a_min=1.0, a_max=None)
    out["congestion_product"] = concurrent_jobs * queue_depth
    out["high_concurrency_flag"] = (concurrent_jobs >= 16).astype(int)
    out["high_queue_flag"] = (queue_depth > 105).astype(int)

    return out[ALL_MODEL_FEATURES]


@dataclass
class OutOfDistributionDetector:
    """Flags rows unlike the training distribution for human review (abstain = -1)."""

    known_tenants: set[str] = field(default_factory=set)
    known_categories: dict[str, set[str]] = field(default_factory=dict)
    numeric_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    upper_quantile: float = 0.995

    @classmethod
    def fit(cls, df: pd.DataFrame, upper_quantile: float = 0.995) -> "OutOfDistributionDetector":
        known_tenants = set(df[GROUP_COL].astype(str).str.strip().unique())
        known_categories = {
            col: set(df[col].astype(str).str.strip().unique())
            for col in CATEGORICAL_FEATURES
        }
        # Track lower bound (0 or min) and upper tail threshold for key continuous/count metrics
        numeric_bounds: dict[str, tuple[float, float]] = {
            "size_mb": (
                max(0.0, float(df["size_mb"].min()) * 0.5),
                float(df["size_mb"].quantile(upper_quantile)),
            ),
            "dest_latency_ms": (
                0.0,
                float(df["dest_latency_ms"].quantile(upper_quantile)),
            ),
            "queue_depth": (
                0.0,
                float(df["queue_depth"].max()) * 1.1,
            ),
            "concurrent_jobs": (
                0.0,
                float(df["concurrent_jobs"].max()) * 1.1,
            ),
        }
        return cls(
            known_tenants=known_tenants,
            known_categories=known_categories,
            numeric_bounds=numeric_bounds,
            upper_quantile=upper_quantile,
        )

    def check_batch(self, df: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
        """Return (is_ood_bool_array, list_of_ood_reasons_per_row)."""
        n = len(df)
        is_ood = np.zeros(n, dtype=bool)
        reasons_per_row: list[list[str]] = [[] for _ in range(n)]

        tenants = df[GROUP_COL].astype(str).str.strip()
        unseen_tenant_mask = ~tenants.isin(self.known_tenants).to_numpy()
        if unseen_tenant_mask.any():
            is_ood |= unseen_tenant_mask
            for idx in np.flatnonzero(unseen_tenant_mask):
                reasons_per_row[idx].append(f"unseen tenant_id '{tenants.iloc[idx]}'")

        for col, allowed in self.known_categories.items():
            vals = df[col].astype(str).str.strip()
            mask = ~vals.isin(allowed).to_numpy()
            if mask.any():
                is_ood |= mask
                for idx in np.flatnonzero(mask):
                    reasons_per_row[idx].append(f"unseen {col} '{vals.iloc[idx]}'")

        for col, (low, high) in self.numeric_bounds.items():
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            nan_mask = np.isnan(vals)
            low_mask = (~nan_mask) & (vals < low)
            high_mask = (~nan_mask) & (vals > high)
            if nan_mask.any():
                is_ood |= nan_mask
                for idx in np.flatnonzero(nan_mask):
                    reasons_per_row[idx].append(f"missing/invalid {col}")
            if low_mask.any():
                is_ood |= low_mask
                for idx in np.flatnonzero(low_mask):
                    reasons_per_row[idx].append(f"{col}={vals[idx]:.2f} below training range (<{low:.2f})")
            if high_mask.any():
                is_ood |= high_mask
                for idx in np.flatnonzero(high_mask):
                    reasons_per_row[idx].append(f"{col}={vals[idx]:.2f} above training range (>{high:.2f})")

        return is_ood, reasons_per_row

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_known_tenants": len(self.known_tenants),
            "known_categories": {k: sorted(v) for k, v in self.known_categories.items()},
            "numeric_bounds": {k: [float(v[0]), float(v[1])] for k, v in self.numeric_bounds.items()},
            "upper_quantile": self.upper_quantile,
        }
