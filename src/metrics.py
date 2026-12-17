"""Evaluation metrics, expected cost computation, ECE, and reliability plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import COST_ABSTAIN, COST_FN, COST_FP, OPTIMAL_ALERT_THRESHOLD


def apply_decision_rule(
    p_fail: np.ndarray,
    is_ood: np.ndarray | None = None,
    threshold: float = OPTIMAL_ALERT_THRESHOLD,
) -> np.ndarray:
    """Apply cost-optimal alert rule with optional OOD abstain (-1).

    Returns integer array with values in {1 (alert), 0 (ok), -1 (review)}.
    """
    decisions = np.where(p_fail >= threshold, 1, 0).astype(int)
    if is_ood is not None:
        decisions = np.where(is_ood, -1, decisions).astype(int)
    return decisions


def compute_expected_cost(
    y_true: np.ndarray,
    decisions: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    cost_abstain: float = COST_ABSTAIN,
) -> dict[str, float]:
    """Compute total and mean expected cost under the 20:2:4 cost matrix."""
    y_true = np.asarray(y_true, dtype=int)
    decisions = np.asarray(decisions, dtype=int)

    n = len(y_true)
    abstain_mask = decisions == -1
    alert_mask = decisions == 1
    ok_mask = decisions == 0

    fn_count = int(((y_true == 1) & ok_mask).sum())
    fp_count = int(((y_true == 0) & alert_mask).sum())
    tp_count = int(((y_true == 1) & alert_mask).sum())
    tn_count = int(((y_true == 0) & ok_mask).sum())
    abstain_count = int(abstain_mask.sum())

    total_cost = fn_count * cost_fn + fp_count * cost_fp + abstain_count * cost_abstain
    mean_cost = float(total_cost / max(n, 1))

    return {
        "n": int(n),
        "total_cost": float(total_cost),
        "mean_cost": mean_cost,
        "fn": fn_count,
        "fp": fp_count,
        "tp": tp_count,
        "tn": tn_count,
        "abstain_count": abstain_count,
        "abstain_rate": float(abstain_count / max(n, 1)),
        "alert_rate": float(alert_mask.sum() / max(n, 1)),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == 0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob > low) & (y_prob <= high)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(y_true[mask].mean())
            bin_conf = float(y_prob[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    is_ood: np.ndarray | None = None,
    threshold: float = OPTIMAL_ALERT_THRESHOLD,
) -> dict[str, Any]:
    """Compute ranking, calibration, and cost metrics (both with and without abstain)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    decisions_no_abstain = apply_decision_rule(y_prob, is_ood=None, threshold=threshold)
    cost_no_abstain = compute_expected_cost(y_true, decisions_no_abstain)

    result: dict[str, Any] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": ece,
        "mean_cost_no_abstain": cost_no_abstain["mean_cost"],
        "cost_details_no_abstain": cost_no_abstain,
    }

    if is_ood is not None:
        decisions_with_abstain = apply_decision_rule(y_prob, is_ood=is_ood, threshold=threshold)
        cost_with_abstain = compute_expected_cost(y_true, decisions_with_abstain)
        result["mean_cost_with_abstain"] = cost_with_abstain["mean_cost"]
        result["abstain_rate"] = cost_with_abstain["abstain_rate"]
        result["cost_details_with_abstain"] = cost_with_abstain

    return result


def save_reliability_plot(
    y_true: np.ndarray,
    prob_series: dict[str, np.ndarray],
    output_path: Path,
    title: str = "Calibration Reliability Diagram (Validation)",
) -> None:
    """Plot calibration reliability curves and probability histograms, saving to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 7.0), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    for label, probs in prob_series.items():
        brier = brier_score_loss(y_true, probs)
        ece = compute_ece(y_true, probs, n_bins=10)
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        ax1.plot(
            mean_pred,
            frac_pos,
            marker="o",
            lw=2,
            label=f"{label} (Brier={brier:.4f}, ECE={ece:.4f})",
        )
        ax2.hist(probs, bins=25, range=(0, 1), alpha=0.35, label=label, density=True)

    ax1.set_ylabel("Observed Failure Fraction")
    ax1.set_title(title)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Predicted Failure Probability")
    ax2.set_ylabel("Density")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
