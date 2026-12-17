"""Model wrappers, probability calibration, and faithful SHAP feature explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_DISPLAY_NAMES,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    OPTIMAL_ALERT_THRESHOLD,
    RANDOM_SEED,
)
from src.features import OutOfDistributionDetector, engineer_features
from src.metrics import apply_decision_rule


def _prep_lgb_frame(X: pd.DataFrame) -> pd.DataFrame:
    out = X[ALL_MODEL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("category")
    return out


class LGBClassifierWrapper(BaseEstimator, ClassifierMixin):
    """LightGBM classifier with native categorical handling and fast TreeSHAP."""

    def __init__(self, **params: Any) -> None:
        default_params: dict[str, Any] = {
            "objective": "binary",
            "n_estimators": 350,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 60,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        default_params.update(params)
        self.params = default_params
        self.model_: lgb.LGBMClassifier | None = None
        self.categories_: dict[str, list[str]] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LGBClassifierWrapper":
        Xp = X[ALL_MODEL_FEATURES].copy()
        self.categories_ = {}
        for col in CATEGORICAL_FEATURES:
            cats = sorted(Xp[col].astype(str).unique().tolist())
            self.categories_[col] = cats
            Xp[col] = pd.Categorical(Xp[col].astype(str), categories=cats)
        self.model_ = lgb.LGBMClassifier(**self.params)
        self.model_.fit(Xp, y)
        return self

    def _align_cats(self, X: pd.DataFrame) -> pd.DataFrame:
        Xp = X[ALL_MODEL_FEATURES].copy()
        for col in CATEGORICAL_FEATURES:
            cats = self.categories_[col]
            s = Xp[col].astype(str)
            Xp[col] = pd.Categorical(s.where(s.isin(cats), other=np.nan), categories=cats)
        return Xp

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        Xp = self._align_cats(X)
        return self.model_.predict_proba(Xp)

    def shap_contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Compute exact TreeSHAP values (shape: n_samples x n_features) via C++ LightGBM."""
        assert self.model_ is not None
        Xp = self._align_cats(X)
        # pred_contrib=True returns (n_samples, n_features + 1); last column is base value
        contribs = self.model_.predict(Xp, pred_contrib=True)
        return np.asarray(contribs[:, :-1], dtype=float)


class XGBClassifierWrapper(BaseEstimator, ClassifierMixin):
    """XGBoost classifier with one-hot encoded categoricals."""

    def __init__(self, **params: Any) -> None:
        default_params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.04,
            "max_depth": 5,
            "min_child_weight": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "eval_metric": "logloss",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }
        default_params.update(params)
        self.params = default_params
        self.pipeline_: Pipeline | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XGBClassifierWrapper":
        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
                ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ]
        )
        clf = xgb.XGBClassifier(**self.params)
        self.pipeline_ = Pipeline([("pre", pre), ("clf", clf)])
        self.pipeline_.fit(X[ALL_MODEL_FEATURES], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.pipeline_ is not None
        return self.pipeline_.predict_proba(X[ALL_MODEL_FEATURES])


def build_logistic_baseline(seed: int = RANDOM_SEED) -> Pipeline:
    """Interpretable linear baseline with standardization and one-hot encoding."""
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
        ]
    )
    clf = LogisticRegression(max_iter=1000, C=0.5, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def build_dummy_baseline(seed: int = RANDOM_SEED) -> DummyClassifier:
    """Trivial baseline predicting training base failure rate."""
    return DummyClassifier(strategy="prior", random_state=seed)


def build_leaky_pipeline(
    cat_cols: list[str], num_cols: list[str], seed: int = RANDOM_SEED
) -> Pipeline:
    """Pipeline for the data-leakage experiment (demonstrates why post-job columns inflate metrics)."""
    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ]
    )
    clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


class ProbabilityCalibrator:
    """Post-hoc probability calibrator supporting 'none', 'sigmoid' (Platt), and 'isotonic'."""

    def __init__(self, method: str = "sigmoid") -> None:
        if method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "none":
            return self
        if self.method == "sigmoid":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            self._platt = LogisticRegression(C=1e6, max_iter=500)
            self._platt.fit(logits, y_true)
        elif self.method == "isotonic":
            self._iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
            self._iso.fit(p, y_true)
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            assert self._platt is not None
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            return np.clip(self._platt.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)
        assert self._iso is not None
        return np.clip(self._iso.predict(p), 1e-6, 1.0 - 1e-6)


@dataclass
class ModelBundle:
    """Serialized production prediction bundle."""

    model: LGBClassifierWrapper
    calibrator: ProbabilityCalibrator
    ood_detector: OutOfDistributionDetector
    feature_names: list[str]
    threshold: float = OPTIMAL_ALERT_THRESHOLD
    model_version: str = MODEL_VERSION

    def predict_batch(self, raw_df: pd.DataFrame, include_reasons: bool = True) -> dict[str, Any]:
        """Run leak-free featurization, calibrated probability, OOD abstain, and TreeSHAP reasons."""
        X_feat = engineer_features(raw_df)
        raw_probs = self.model.predict_proba(X_feat)[:, 1]
        p_fail = self.calibrator.predict(raw_probs)

        is_ood, ood_reasons = self.ood_detector.check_batch(raw_df)
        decisions = apply_decision_rule(p_fail, is_ood=is_ood, threshold=self.threshold)

        reasons_list: list[list[dict[str, Any]]] | None = None
        if include_reasons:
            shap_vals = self.model.shap_contributions(X_feat)
            reasons_list = format_top_reasons(
                X_feat=X_feat,
                shap_vals=shap_vals,
                feature_names=self.feature_names,
                ood_reasons=ood_reasons,
                top_k=3,
            )

        return {
            "p_fail": p_fail,
            "decision": decisions,
            "is_ood": is_ood,
            "reasons": reasons_list,
            "model_version": self.model_version,
        }


def format_top_reasons(
    X_feat: pd.DataFrame,
    shap_vals: np.ndarray,
    feature_names: list[str],
    ood_reasons: list[list[str]] | None = None,
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Extract top-k faithful SHAP reasons per row (prepends OOD alert if triggered)."""
    n_rows = len(X_feat)
    # Use numpy arrays for fast iteration over 1,000+ rows
    abs_shap = np.abs(shap_vals)
    top_indices = np.argpartition(-abs_shap, kth=min(top_k, shap_vals.shape[1] - 1), axis=1)[:, :top_k]

    values_matrix = X_feat[feature_names].to_numpy(dtype=object)
    out: list[list[dict[str, Any]]] = []

    for i in range(n_rows):
        idxs = top_indices[i]
        # Sort the top_k indices by descending |shap|
        idxs = idxs[np.argsort(-abs_shap[i, idxs])]
        row_reasons: list[dict[str, Any]] = []

        if ood_reasons and ood_reasons[i]:
            row_reasons.append(
                {
                    "feature": "ood_abstain_guard",
                    "value": "; ".join(ood_reasons[i]),
                    "contribution": 0.0,
                    "direction": "review_required",
                    "summary": f"Out-of-distribution input ({'; '.join(ood_reasons[i])}) -> sent to human review",
                }
            )

        for j in idxs:
            if len(row_reasons) >= top_k:
                break
            fname = feature_names[j]
            val = values_matrix[i, j]
            contrib = float(shap_vals[i, j])
            if isinstance(val, (float, np.floating)):
                val_fmt = round(float(val), 3)
            elif isinstance(val, (int, np.integer)):
                val_fmt = int(val)
            else:
                val_fmt = str(val)
            direction = "increases_risk" if contrib >= 0 else "decreases_risk"
            label = FEATURE_DISPLAY_NAMES.get(fname, fname)
            sign = "+" if contrib >= 0 else ""
            row_reasons.append(
                {
                    "feature": fname,
                    "value": val_fmt,
                    "contribution": round(contrib, 4),
                    "direction": direction,
                    "summary": f"{label}={val_fmt} ({sign}{contrib:.3f} log-odds SHAP)",
                }
            )

        out.append(row_reasons)
    return out
