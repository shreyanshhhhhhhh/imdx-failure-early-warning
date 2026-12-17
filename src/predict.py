"""Batch prediction CLI for `make predict INPUT=future.csv OUTPUT=pred.csv`."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import ID_COL, KNOWN_AT_START_COLS, MODEL_BUNDLE_PATH


def predict_file(input_path: Path, output_path: Path, bundle_path: Path = MODEL_BUNDLE_PATH) -> pd.DataFrame:
    """Load trained bundle, score input CSV (job-start columns only), and write job_id,p_fail,decision."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Run `make run` first.")

    df = pd.read_csv(input_path)
    missing = [c for c in KNOWN_AT_START_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required job-start columns: {missing}")

    bundle = joblib.load(bundle_path)
    preds = bundle.predict_batch(df, include_reasons=False)

    out_df = pd.DataFrame(
        {
            ID_COL: df[ID_COL].astype(str),
            "p_fail": pd.Series(preds["p_fail"]).round(6),
            "decision": preds["decision"].astype(int),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch predictions on future job-start CSV.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with job-start columns.")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV path (job_id, p_fail, decision).")
    parser.add_argument("--model", default=MODEL_BUNDLE_PATH, type=Path, help="Path to saved model bundle.")
    args = parser.parse_args()

    out_df = predict_file(args.input, args.output, args.model)
    counts = out_df["decision"].value_counts().to_dict()
    print(f"Wrote {len(out_df)} predictions to {args.output} (decision counts: {counts})")


if __name__ == "__main__":
    main()
