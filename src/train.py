"""Training, validation, calibration, and artifact generation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.config import (
    ALL_MODEL_FEATURES,
    ARTIFACT_DIR,
    CATEGORICAL_FEATURES,
    COST_FN,
    COST_FP,
    DATA_PATH,
    GROUP_COL,
    LEAKY_COLS,
    MODEL_BUNDLE_PATH,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    OPTIMAL_ALERT_THRESHOLD,
    RANDOM_SEED,
    RELIABILITY_PLOT_PATH,
    RESULTS_SUMMARY_PATH,
    RESULTS_TABLE_PATH,
    TARGET_COL,
)
from src.features import OutOfDistributionDetector, engineer_features
from src.metrics import (
    apply_decision_rule,
    compute_expected_cost,
    evaluate_probabilities,
    save_reliability_plot,
)
from src.models import (
    LGBClassifierWrapper,
    ModelBundle,
    ProbabilityCalibrator,
    XGBClassifierWrapper,
    build_dummy_baseline,
    build_leaky_pipeline,
    build_logistic_baseline,
)
from src.validation import (
    build_validation_splits,
    iter_expanding_time_indices,
    iter_group_kfold_indices,
)


def _oof_lgb_probs(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    params: dict[str, Any],
    n_splits: int = 5,
) -> np.ndarray:
    """Compute leak-free out-of-fold probabilities grouped by tenant_id."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(X), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        clf = LGBClassifierWrapper(**params)
        clf.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def _tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tune LightGBM hyperparameters using 5-fold GroupKFold by tenant on expected cost."""
    candidates = [
        {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 80},
        {"n_estimators": 350, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 60},
        {"n_estimators": 450, "learning_rate": 0.02, "num_leaves": 31, "max_depth": 5, "min_child_samples": 100},
        {"n_estimators": 300, "learning_rate": 0.04, "num_leaves": 63, "max_depth": 7, "min_child_samples": 50},
    ]
    tuning_log: list[dict[str, Any]] = []
    best_params = candidates[0]
    best_cost = float("inf")

    for params in candidates:
        oof_probs = _oof_lgb_probs(X_train, y_train, groups_train, params=params, n_splits=5)
        metrics = evaluate_probabilities(y_train, oof_probs)
        entry = {
            "params": params,
            "oof_roc_auc": metrics["roc_auc"],
            "oof_brier": metrics["brier"],
            "oof_mean_cost": metrics["mean_cost_no_abstain"],
        }
        tuning_log.append(entry)
        if metrics["mean_cost_no_abstain"] < best_cost:
            best_cost = metrics["mean_cost_no_abstain"]
            best_params = params

    return best_params, tuning_log


def run_training(data_path: Path = DATA_PATH, artifact_dir: Path = ARTIFACT_DIR) -> dict[str, Any]:
    """Execute full audit, validation, model comparison, calibration, and bundle export."""
    np.random.seed(RANDOM_SEED)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    y_all = df[TARGET_COL].to_numpy(dtype=int)

    splits = build_validation_splits(df, cutoff_date="2026-06-01", n_holdout_tenants=12, seed=RANDOM_SEED)

    X_train = engineer_features(splits.train_df)
    y_train = splits.train_df[TARGET_COL].to_numpy(dtype=int)
    groups_train = splits.train_df[GROUP_COL].astype(str).to_numpy()

    X_val_time = engineer_features(splits.val_time_df)
    y_val_time = splits.val_time_df[TARGET_COL].to_numpy(dtype=int)

    X_val_tenant = engineer_features(splits.val_tenant_df)
    y_val_tenant = splits.val_tenant_df[TARGET_COL].to_numpy(dtype=int)

    X_val_reality = engineer_features(splits.val_reality_df)
    y_val_reality = splits.val_reality_df[TARGET_COL].to_numpy(dtype=int)

    # Combined unseen validation union (all rows in June OR unseen tenants)
    val_union_df = pd.concat([splits.val_time_df, splits.val_tenant_df, splits.val_reality_df], axis=0)
    X_val_union = engineer_features(val_union_df)
    y_val_union = val_union_df[TARGET_COL].to_numpy(dtype=int)

    # 1. Leakage Damage Experiment
    leaky_cat = CATEGORICAL_FEATURES + ["error_code"]
    leaky_num = [
        "size_mb", "hour_of_day", "day_of_week", "concurrent_jobs",
        "queue_depth", "dest_latency_ms", "chunk_size_mb", "quota_warning",
        "actual_duration_s", "retry_count", "partial_bytes_transferred",
    ]
    leaky_df_train = splits.train_df.copy()
    leaky_df_train["error_code"] = leaky_df_train["error_code"].fillna("NONE")
    leaky_df_val = splits.val_reality_df.copy()
    leaky_df_val["error_code"] = leaky_df_val["error_code"].fillna("NONE")

    leaky_clf = build_leaky_pipeline(leaky_cat, leaky_num, seed=RANDOM_SEED)
    leaky_clf.fit(leaky_df_train[leaky_cat + leaky_num], y_train)
    leaky_probs = leaky_clf.predict_proba(leaky_df_val[leaky_cat + leaky_num])[:, 1]
    leaky_metrics = evaluate_probabilities(y_val_reality, leaky_probs)

    # 2. Plain Random Split vs Reality Splits (including a variant WITH tenant_id to show tenant memorization)
    X_all_clean = engineer_features(df)
    lgb_rand = LGBClassifierWrapper()
    lgb_rand.fit(X_all_clean.iloc[splits.random_train_idx], y_all[splits.random_train_idx])
    rand_probs = lgb_rand.predict_proba(X_all_clean.iloc[splits.random_val_idx])[:, 1]
    random_split_metrics = evaluate_probabilities(y_all[splits.random_val_idx], rand_probs)

    # Also test including tenant_id as a feature on random vs unseen-tenant split
    leaky_tenant_pipe = build_leaky_pipeline(
        CATEGORICAL_FEATURES + [GROUP_COL], NUMERIC_FEATURES, seed=RANDOM_SEED
    )
    X_with_tenant_all = pd.concat([X_all_clean, df[[GROUP_COL]].astype(str)], axis=1)
    leaky_tenant_pipe.fit(
        X_with_tenant_all.iloc[splits.random_train_idx], y_all[splits.random_train_idx]
    )
    rand_with_tenant_probs = leaky_tenant_pipe.predict_proba(
        X_with_tenant_all.iloc[splits.random_val_idx]
    )[:, 1]
    random_with_tenant_metrics = evaluate_probabilities(
        y_all[splits.random_val_idx], rand_with_tenant_probs
    )

    # 3. Tune LightGBM and train all 4 models on train_df
    best_lgb_params, tuning_log = _tune_lightgbm(X_train, y_train, groups_train)

    models: dict[str, Any] = {
        "DummyBaseline": build_dummy_baseline(RANDOM_SEED),
        "LogisticRegression": build_logistic_baseline(RANDOM_SEED),
        "LightGBM_Tuned": LGBClassifierWrapper(**best_lgb_params),
        "XGBoost": XGBClassifierWrapper(),
    }

    ood_train = OutOfDistributionDetector.fit(splits.train_df, upper_quantile=0.995)
    ood_val_time, _ = ood_train.check_batch(splits.val_time_df)
    ood_val_tenant, _ = ood_train.check_batch(splits.val_tenant_df)
    ood_val_reality, _ = ood_train.check_batch(splits.val_reality_df)
    ood_val_union, _ = ood_train.check_batch(val_union_df)

    eval_sets = {
        "val_time_only": (X_val_time, y_val_time, ood_val_time),
        "val_tenant_only": (X_val_tenant, y_val_tenant, ood_val_tenant),
        "val_reality_combined": (X_val_reality, y_val_reality, ood_val_reality),
        "val_union_all": (X_val_union, y_val_union, ood_val_union),
    }

    model_results: dict[str, dict[str, Any]] = {}
    table_rows: list[dict[str, Any]] = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        model_results[name] = {}
        for split_name, (Xs, ys, ood_mask) in eval_sets.items():
            probs = model.predict_proba(Xs)[:, 1]
            res = evaluate_probabilities(ys, probs, is_ood=ood_mask)
            model_results[name][split_name] = res
            table_rows.append(
                {
                    "model": name,
                    "split": split_name,
                    "roc_auc": round(res["roc_auc"], 4),
                    "pr_auc": round(res["pr_auc"], 4),
                    "brier": round(res["brier"], 4),
                    "ece": round(res["ece"], 4),
                    "mean_cost_no_abstain": round(res["mean_cost_no_abstain"], 4),
                    "mean_cost_with_abstain": round(res["mean_cost_with_abstain"], 4),
                    "abstain_rate": round(res["abstain_rate"], 4),
                }
            )

    # 4. Cross-validation stability (5-fold GroupKFold & Expanding Time CV) for LightGBM_Tuned
    gkf_scores = []
    for fold_idx, (tr_idx, va_idx) in enumerate(iter_group_kfold_indices(df, n_splits=5)):
        clf = LGBClassifierWrapper(**best_lgb_params)
        clf.fit(X_all_clean.iloc[tr_idx], y_all[tr_idx])
        p_va = clf.predict_proba(X_all_clean.iloc[va_idx])[:, 1]
        m = evaluate_probabilities(y_all[va_idx], p_va)
        gkf_scores.append({"fold": fold_idx, "roc_auc": m["roc_auc"], "mean_cost": m["mean_cost_no_abstain"], "brier": m["brier"]})

    time_cv_scores = []
    for month_label, tr_idx, va_idx in iter_expanding_time_indices(df):
        clf = LGBClassifierWrapper(**best_lgb_params)
        clf.fit(X_all_clean.iloc[tr_idx], y_all[tr_idx])
        p_va = clf.predict_proba(X_all_clean.iloc[va_idx])[:, 1]
        m = evaluate_probabilities(y_all[va_idx], p_va)
        time_cv_scores.append({"val_month": month_label, "n_val": int(len(va_idx)), "roc_auc": m["roc_auc"], "mean_cost": m["mean_cost_no_abstain"], "brier": m["brier"]})

    # 5. Calibration evaluation on train_df OOF -> evaluated on val_reality & val_time
    oof_train_probs = _oof_lgb_probs(X_train, y_train, groups_train, params=best_lgb_params, n_splits=5)
    lgb_fitted = models["LightGBM_Tuned"]
    raw_val_reality = lgb_fitted.predict_proba(X_val_reality)[:, 1]
    raw_val_time = lgb_fitted.predict_proba(X_val_time)[:, 1]
    raw_val_union = lgb_fitted.predict_proba(X_val_union)[:, 1]

    calibration_comparison: dict[str, dict[str, Any]] = {}
    cal_probs_for_plot: dict[str, np.ndarray] = {}

    for method in ["none", "sigmoid", "isotonic"]:
        cal = ProbabilityCalibrator(method=method).fit(oof_train_probs, y_train)
        p_reality = cal.predict(raw_val_reality)
        p_time = cal.predict(raw_val_time)
        p_union = cal.predict(raw_val_union)
        calibration_comparison[method] = {
            "val_reality": evaluate_probabilities(y_val_reality, p_reality, is_ood=ood_val_reality),
            "val_time_only": evaluate_probabilities(y_val_time, p_time, is_ood=ood_val_time),
            "val_union_all": evaluate_probabilities(y_val_union, p_union, is_ood=ood_val_union),
        }
        label = {"none": "LightGBM (Uncalibrated)", "sigmoid": "LightGBM + Platt (Sigmoid)", "isotonic": "LightGBM + Isotonic"}[method]
        cal_probs_for_plot[label] = p_union

    # Pick calibration method with lowest Brier score on val_union_all
    best_cal_method = min(
        ["none", "sigmoid", "isotonic"],
        key=lambda m: calibration_comparison[m]["val_union_all"]["brier"],
    )

    save_reliability_plot(
        y_true=y_val_union,
        prob_series=cal_probs_for_plot,
        output_path=artifact_dir / "reliability_plot.png",
        title="Calibration Reliability (Out-of-Time & Unseen-Tenant Validation)",
    )

    # 6. Cost sensitivity check (what if false-alarm cost doubles from 2 to 4?)
    best_cal_probs_time = calibration_comparison[best_cal_method]["val_time_only"]
    cal_best_obj = ProbabilityCalibrator(method=best_cal_method).fit(oof_train_probs, y_train)
    p_time_best = cal_best_obj.predict(raw_val_time)
    threshold_orig = OPTIMAL_ALERT_THRESHOLD  # 2 / (20 + 2) = 0.0909
    threshold_doubled_fp = (2 * COST_FP) / (COST_FN + 2 * COST_FP)  # 4 / (20 + 4) = 0.1667

    dec_orig = apply_decision_rule(p_time_best, is_ood=ood_val_time, threshold=threshold_orig)
    dec_doubled = apply_decision_rule(p_time_best, is_ood=ood_val_time, threshold=threshold_doubled_fp)
    cost_orig = compute_expected_cost(y_val_time, dec_orig, cost_fn=20.0, cost_fp=2.0, cost_abstain=4.0)
    cost_doubled_with_old_thresh = compute_expected_cost(y_val_time, dec_orig, cost_fn=20.0, cost_fp=4.0, cost_abstain=4.0)
    cost_doubled_with_new_thresh = compute_expected_cost(y_val_time, dec_doubled, cost_fn=20.0, cost_fp=4.0, cost_abstain=4.0)

    # Add calibrated winner to results table
    cal_win = calibration_comparison[best_cal_method]["val_reality_combined"] if "val_reality_combined" in calibration_comparison[best_cal_method] else calibration_comparison[best_cal_method]["val_reality"]
    table_rows.append(
        {
            "model": f"LightGBM_Tuned+Cal({best_cal_method})",
            "split": "val_reality_combined",
            "roc_auc": round(cal_win["roc_auc"], 4),
            "pr_auc": round(cal_win["pr_auc"], 4),
            "brier": round(cal_win["brier"], 4),
            "ece": round(cal_win["ece"], 4),
            "mean_cost_no_abstain": round(cal_win["mean_cost_no_abstain"], 4),
            "mean_cost_with_abstain": round(cal_win["mean_cost_with_abstain"], 4),
            "abstain_rate": round(cal_win["abstain_rate"], 4),
        }
    )

    results_df = pd.DataFrame(table_rows)
    results_df.to_csv(artifact_dir / "results_table.csv", index=False)

    # 7. Fit final production bundle on ALL 40,000 rows of train.csv
    #    using 5-fold GroupKFold OOF calibration so all 60 known tenants & June bounds are represented.
    groups_all = df[GROUP_COL].astype(str).to_numpy()
    oof_full = _oof_lgb_probs(X_all_clean, y_all, groups_all, params=best_lgb_params, n_splits=5)
    final_calibrator = ProbabilityCalibrator(method=best_cal_method).fit(oof_full, y_all)
    final_model = LGBClassifierWrapper(**best_lgb_params).fit(X_all_clean, y_all)
    final_ood = OutOfDistributionDetector.fit(df, upper_quantile=0.995)

    bundle = ModelBundle(
        model=final_model,
        calibrator=final_calibrator,
        ood_detector=final_ood,
        feature_names=ALL_MODEL_FEATURES,
        threshold=OPTIMAL_ALERT_THRESHOLD,
        model_version=MODEL_VERSION,
    )
    joblib.dump(bundle, artifact_dir / "model_bundle.joblib")

    summary: dict[str, Any] = {
        "dataset": {
            "n_rows": int(len(df)),
            "failure_rate": float(y_all.mean()),
            "n_tenants": int(df[GROUP_COL].nunique()),
            "held_out_tenants": splits.held_out_tenants,
            "train_core_rows": int(len(splits.train_df)),
            "val_time_rows": int(len(splits.val_time_df)),
            "val_tenant_rows": int(len(splits.val_tenant_df)),
            "val_reality_rows": int(len(splits.val_reality_df)),
        },
        "leakage_experiment": {
            "leaky_columns": LEAKY_COLS,
            "leaky_val_reality": leaky_metrics,
        },
        "random_vs_reality": {
            "random_split_clean_features": random_split_metrics,
            "random_split_with_tenant_id": random_with_tenant_metrics,
            "val_reality_clean_lgb": model_results["LightGBM_Tuned"]["val_reality_combined"],
        },
        "tuning_log": tuning_log,
        "best_lgb_params": best_lgb_params,
        "model_results": model_results,
        "group_kfold_5_lgb": gkf_scores,
        "expanding_time_cv_lgb": time_cv_scores,
        "calibration_comparison": calibration_comparison,
        "best_calibration_method": best_cal_method,
        "threshold_sensitivity_val_time": {
            "threshold_orig": threshold_orig,
            "threshold_doubled_fp": threshold_doubled_fp,
            "cost_at_fp2": cost_orig,
            "cost_at_fp4_old_threshold": cost_doubled_with_old_thresh,
            "cost_at_fp4_new_threshold": cost_doubled_with_new_thresh,
        },
        "ood_detector_full": final_ood.to_dict(),
        "ood_detector_train_core": ood_train.to_dict(),
    }

    with open(artifact_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    summary = run_training()
    print("=== Training Complete ===")
    print("Best LightGBM params:", summary["best_lgb_params"])
    print("Best calibration method:", summary["best_calibration_method"])
    print("Leaky val_reality ROC-AUC:", round(summary["leakage_experiment"]["leaky_val_reality"]["roc_auc"], 4))
    print("Random split clean ROC-AUC:", round(summary["random_vs_reality"]["random_split_clean_features"]["roc_auc"], 4))
    print("Random split w/ tenant_id ROC-AUC:", round(summary["random_vs_reality"]["random_split_with_tenant_id"]["roc_auc"], 4))
    print("\n--- Results Table ---")
    print(pd.read_csv(RESULTS_TABLE_PATH).to_string(index=False))
