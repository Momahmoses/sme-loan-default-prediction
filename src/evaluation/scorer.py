"""
Model evaluation: AUC-ROC, Precision-Recall, calibration, business impact.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, brier_score_loss, confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "data/evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def full_evaluation(y_true: pd.Series, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "auc_roc": round(roc_auc_score(y_true, y_proba), 4),
        "avg_precision": round(average_precision_score(y_true, y_proba), 4),
        "brier_score": round(brier_score_loss(y_true, y_proba), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "threshold": threshold,
    }


def business_impact(y_true, y_proba, avg_loan_amount: float = 500_000,
                    threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    true_defaults_caught = tp
    missed_defaults = fn
    falsely_rejected = fp

    prevented_loss = true_defaults_caught * avg_loan_amount * 0.6
    missed_loss = missed_defaults * avg_loan_amount * 0.6
    opportunity_cost = falsely_rejected * avg_loan_amount * 0.15

    baseline_default_rate = y_true.mean()
    baseline_loss = sum(y_true) * avg_loan_amount * 0.6

    return {
        "defaults_caught": int(true_defaults_caught),
        "defaults_missed": int(missed_defaults),
        "good_loans_rejected": int(falsely_rejected),
        "prevented_loss_NGN": f"₦{prevented_loss:,.0f}",
        "missed_loss_NGN": f"₦{missed_loss:,.0f}",
        "opportunity_cost_NGN": f"₦{opportunity_cost:,.0f}",
        "net_benefit_NGN": f"₦{prevented_loss - missed_loss - opportunity_cost:,.0f}",
        "baseline_loss_NGN": f"₦{baseline_loss:,.0f}",
        "loss_reduction_pct": round((1 - missed_loss / baseline_loss) * 100, 1),
    }


def plot_roc_curve(y_true, y_proba, label="Ensemble"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Loan Default Prediction")
    ax.legend()
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/roc_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
