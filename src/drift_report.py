"""Data drift report comparing a new unlabeled batch against training reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, DATA_PATH, TIMESTAMP_COL
from src.validation import build_validation_splits

NUMERIC_DRIFT_COLS = [
    "size_mb",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "hour_of_day",
    "day_of_week",
    "quota_warning",
]

CATEGORICAL_DRIFT_COLS = [
    "tenant_id",
    "file_type",
    "protocol",
    "source",
    "region",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bins."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) <= 2:
        # Discrete / low-cardinality numeric column: compare exact value frequencies
        cats = np.unique(np.concatenate([expected, actual]))
        exp_counts = np.array([(expected == c).sum() for c in cats], dtype=float)
        act_counts = np.array([(actual == c).sum() for c in cats], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(expected, bins=edges)
        act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def compute_categorical_psi(ref_series: pd.Series, batch_series: pd.Series) -> tuple[float, list[str], float]:
    """Compute PSI and unseen category statistics for a categorical column."""
    ref_vals = ref_series.astype(str).str.strip()
    batch_vals = batch_series.astype(str).str.strip()

    ref_set = set(ref_vals.unique())
    batch_set = set(batch_vals.unique())
    unseen = sorted(batch_set - ref_set)
    unseen_row_rate = float((~batch_vals.isin(ref_set)).mean()) if len(batch_vals) > 0 else 0.0

    all_cats = sorted(ref_set | batch_set)
    ref_freq = ref_vals.value_counts(normalize=True)
    batch_freq = batch_vals.value_counts(normalize=True)

    eps = 1e-4
    psi = 0.0
    for c in all_cats:
        p = max(float(ref_freq.get(c, 0.0)), eps)
        q = max(float(batch_freq.get(c, 0.0)), eps)
        psi += (q - p) * np.log(q / p)
    return float(psi), unseen, unseen_row_rate


def analyze_drift(
    ref_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    batch_name: str = "new_batch",
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alpha: float = 0.01,
) -> dict[str, Any]:
    """Compare an unlabeled batch against reference training data."""
    numeric_report: list[dict[str, Any]] = []
    categorical_report: list[dict[str, Any]] = []
    flagged_features: list[str] = []

    for col in NUMERIC_DRIFT_COLS:
        if col not in ref_df.columns or col not in batch_df.columns:
            continue
        r_vals = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(dtype=float)
        b_vals = pd.to_numeric(batch_df[col], errors="coerce").to_numpy(dtype=float)
        psi = compute_psi(r_vals, b_vals, n_bins=10)
        ks_res = ks_2samp(r_vals[~np.isnan(r_vals)], b_vals[~np.isnan(b_vals)])
        ks_stat = float(ks_res.statistic)
        ks_p = float(ks_res.pvalue)

        # Flag if PSI crosses moderate threshold OR statistically significant & material KS shift
        is_flagged = bool(psi >= psi_warn or (ks_p < ks_alpha and ks_stat >= 0.05))
        severity = "high" if psi >= psi_alert else ("moderate" if is_flagged else "ok")
        if is_flagged:
            flagged_features.append(col)

        numeric_report.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(ks_stat, 4),
                "ks_pvalue": round(ks_p, 6),
                "ref_mean": round(float(np.nanmean(r_vals)), 3),
                "batch_mean": round(float(np.nanmean(b_vals)), 3),
                "ref_p90": round(float(np.nanquantile(r_vals, 0.9)), 3),
                "batch_p90": round(float(np.nanquantile(b_vals, 0.9)), 3),
                "severity": severity,
                "flagged": is_flagged,
            }
        )

    for col in CATEGORICAL_DRIFT_COLS:
        if col not in ref_df.columns or col not in batch_df.columns:
            continue
        psi, unseen, unseen_rate = compute_categorical_psi(ref_df[col], batch_df[col])
        is_flagged = bool(psi >= psi_warn or len(unseen) > 0)
        severity = "high" if (psi >= psi_alert or unseen_rate >= 0.05) else ("moderate" if is_flagged else "ok")
        if is_flagged:
            flagged_features.append(col)

        categorical_report.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "n_unseen_values": len(unseen),
                "unseen_values_sample": unseen[:10],
                "unseen_row_rate": round(unseen_rate, 4),
                "severity": severity,
                "flagged": is_flagged,
            }
        )

    return {
        "batch_name": batch_name,
        "ref_rows": int(len(ref_df)),
        "batch_rows": int(len(batch_df)),
        "flagged_features": flagged_features,
        "numeric": numeric_report,
        "categorical": categorical_report,
    }


def run_validation_weeks_drift(
    data_path: Path = DATA_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
) -> dict[str, Any]:
    """Run drift checks across June 2026 validation weeks (and unseen-tenant slice) vs Jan-May train_df."""
    df = pd.read_csv(data_path)
    splits = build_validation_splits(df, cutoff_date="2026-06-01", n_holdout_tenants=12, seed=42)
    ref_df = splits.train_df

    june_df = df[pd.to_datetime(df[TIMESTAMP_COL]) >= pd.Timestamp("2026-06-01")].copy()
    june_df["week"] = pd.to_datetime(june_df[TIMESTAMP_COL]).dt.to_period("W").astype(str)

    weekly_reports = []
    for week_label, w_df in june_df.groupby("week"):
        weekly_reports.append(analyze_drift(ref_df, w_df, batch_name=f"val_week_{week_label}"))

    reality_report = analyze_drift(ref_df, splits.val_reality_df, batch_name="val_reality_june_unseen_tenants")
    full_june_report = analyze_drift(ref_df, june_df, batch_name="val_june_all")

    payload = {
        "reference": "Jan-May 2026 (48 training tenants)",
        "full_june_vs_train": full_june_report,
        "val_reality_vs_train": reality_report,
        "weekly_june_reports": weekly_reports,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    with open(artifact_dir / "drift_report_validation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# IMDX Validation Drift Report",
        "",
        f"Reference window: Jan-May 2026, 48 training tenants (`n={len(ref_df)}`)",
        "",
        "## 1. Weekly June 2026 Validation Batches vs Reference",
        "",
        "| Batch | Rows | Flagged Features | Max Numeric PSI | Unseen Tenant Rate |",
        "|---|---:|---|---:|---:|",
    ]
    for r in weekly_reports:
        max_psi = max((x["psi"] for x in r["numeric"]), default=0.0)
        tenant_row = next((x for x in r["categorical"] if x["feature"] == "tenant_id"), None)
        unseen_t = tenant_row["unseen_row_rate"] if tenant_row else 0.0
        flagged = ", ".join(r["flagged_features"]) if r["flagged_features"] else "none"
        lines.append(f"| `{r['batch_name']}` | {r['batch_rows']} | {flagged} | {max_psi:.4f} | {unseen_t:.2%} |")

    lines.extend(["", "## 2. Full June 2026 Numeric Feature Summary", "", "| Feature | PSI | KS Stat | KS p-value | Ref Mean | June Mean | Ref p90 | June p90 | Flagged |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for x in full_june_report["numeric"]:
        lines.append(
            f"| `{x['feature']}` | {x['psi']:.4f} | {x['ks_stat']:.4f} | {x['ks_pvalue']:.4g} | {x['ref_mean']} | {x['batch_mean']} | {x['ref_p90']} | {x['batch_p90']} | {x['flagged']} |"
        )

    lines.extend(["", "## 3. Unseen-Tenant Reality Slice Categorical Drift", "", "| Feature | PSI | Unseen Values | Unseen Row Rate | Flagged |", "|---|---:|---:|---:|---|"])
    for x in reality_report["categorical"]:
        lines.append(
            f"| `{x['feature']}` | {x['psi']:.4f} | {x['n_unseen_values']} | {x['unseen_row_rate']:.2%} | {x['flagged']} |"
        )

    (artifact_dir / "drift_report_validation.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a new batch against training data for feature/category drift.")
    parser.add_argument("--reference", type=Path, default=None, help="Path to reference CSV (defaults to train.csv).")
    parser.add_argument("--batch", type=Path, default=None, help="Path to new unlabeled batch CSV.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    if args.batch is None:
        payload = run_validation_weeks_drift()
        print("Validation weeks drift report generated at artifacts/drift_report_validation.md")
        print("Full June flagged:", payload["full_june_vs_train"]["flagged_features"])
        print("Reality slice flagged:", payload["val_reality_vs_train"]["flagged_features"])
    else:
        ref_path = args.reference or DATA_PATH
        ref_df = pd.read_csv(ref_path)
        batch_df = pd.read_csv(args.batch)
        report = analyze_drift(ref_df, batch_df, batch_name=args.batch.name)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
