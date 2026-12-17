"""Validation splits matching production reality (time + unseen tenants) vs random."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

from src.config import GROUP_COL, RANDOM_SEED, TARGET_COL, TIMESTAMP_COL


@dataclass
class ValidationSplits:
    """Container for reality-aligned and diagnostic splits."""

    # Main production-reality split:
    # - train_df: Jan-May 2026, 48 seen tenants
    # - val_time_df: June 2026, 48 seen tenants (temporal shift only)
    # - val_tenant_df: Jan-May 2026, 12 unseen tenants (new customer shift only)
    # - val_reality_df: June 2026, 12 unseen tenants (both future dates & unseen tenants)
    train_df: pd.DataFrame
    val_time_df: pd.DataFrame
    val_tenant_df: pd.DataFrame
    val_reality_df: pd.DataFrame

    # Pure time-based split (all 60 tenants): Jan-May vs June
    time_train_idx: np.ndarray
    time_val_idx: np.ndarray

    # Pure random split (diagnostic only — flattered by temporal & tenant leakage)
    random_train_idx: np.ndarray
    random_val_idx: np.ndarray

    # Deterministic tenant holdout set
    held_out_tenants: list[str]


def build_validation_splits(
    df: pd.DataFrame,
    cutoff_date: str = "2026-06-01",
    n_holdout_tenants: int = 12,
    seed: int = RANDOM_SEED,
) -> ValidationSplits:
    """Construct time-based, tenant-grouped, combined reality, and random splits."""
    ts = pd.to_datetime(df[TIMESTAMP_COL])
    cutoff = pd.Timestamp(cutoff_date)

    rng = np.random.default_rng(seed)
    all_tenants = np.array(sorted(df[GROUP_COL].astype(str).unique()))
    held_out_tenants = sorted(
        rng.choice(all_tenants, size=n_holdout_tenants, replace=False).tolist()
    )

    is_future = (ts >= cutoff).to_numpy()
    is_unseen_tenant = df[GROUP_COL].astype(str).isin(held_out_tenants).to_numpy()

    train_df = df.loc[(~is_future) & (~is_unseen_tenant)].copy()
    val_time_df = df.loc[is_future & (~is_unseen_tenant)].copy()
    val_tenant_df = df.loc[(~is_future) & is_unseen_tenant].copy()
    val_reality_df = df.loc[is_future & is_unseen_tenant].copy()

    time_train_idx = np.flatnonzero(~is_future)
    time_val_idx = np.flatnonzero(is_future)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    random_train_idx, random_val_idx = next(splitter.split(df, df[TARGET_COL]))

    return ValidationSplits(
        train_df=train_df,
        val_time_df=val_time_df,
        val_tenant_df=val_tenant_df,
        val_reality_df=val_reality_df,
        time_train_idx=time_train_idx,
        time_val_idx=time_val_idx,
        random_train_idx=random_train_idx,
        random_val_idx=random_val_idx,
        held_out_tenants=held_out_tenants,
    )


def iter_group_kfold_indices(
    df: pd.DataFrame, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) grouped by tenant_id so no tenant overlaps."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, df[TARGET_COL], groups=df[GROUP_COL].astype(str)))


def iter_expanding_time_indices(df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Yield monthly expanding-window time splits (train months < m, val month == m)."""
    months = pd.to_datetime(df[TIMESTAMP_COL]).dt.month.to_numpy()
    folds = []
    for val_month in [3, 4, 5, 6]:
        tr = np.flatnonzero(months < val_month)
        va = np.flatnonzero(months == val_month)
        folds.append((f"2026-0{val_month}", tr, va))
    return folds
