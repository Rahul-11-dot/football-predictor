"""
evaluate.py
-----------
Model evaluation:
  - Accuracy, classification report
  - Feature importance plot
  - Calibration curve
  - Brier score
  - Confusion matrix
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

from features import FEATURE_COLS
from model import load_outcome_model, time_based_split, TEST_SEASON


PLOTS_DIR = "plots"


def evaluate_outcome_model(data: pd.DataFrame):
    """Run full evaluation of the outcome model on the holdout season."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    model = load_outcome_model()
    _, test = time_based_split(data, TEST_SEASON)

    X_test = test[FEATURE_COLS].fillna(0)
    y_test = test["Result"]

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== Outcome Model Evaluation (Season {TEST_SEASON}) ===")
    print(f"Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Away win", "Draw", "Home win"]))

    # Brier score per class
    for i, label in enumerate(["Away win", "Draw", "Home win"]):
        brier = brier_score_loss((y_test == i).astype(int), y_proba[:, i])
        print(f"Brier score [{label}]: {brier:.4f}  (lower = better)")

    _plot_confusion_matrix(y_test, y_pred)
    _plot_feature_importance(model, X_test)
    _plot_calibration(y_test, y_proba)
    print(f"\nPlots saved to {PLOTS_DIR}/")


def _plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Away win", "Draw", "Home win"],
        yticklabels=["Away win", "Draw", "Home win"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def _plot_feature_importance(pipeline, X_test):
    """Extract feature importance from the XGBoost inside the pipeline."""
    try:
        # Navigate Pipeline → CalibratedClassifierCV → XGBClassifier
        calibrated = pipeline.named_steps["model"]
        # Average importance across calibration folds
        importances = np.mean(
            [est.feature_importances_ for est in calibrated.calibrated_classifiers_],
            axis=0,
        )
        feat_imp = pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(7, 5))
        feat_imp.plot(kind="barh", ax=ax, color="#185FA5")
        ax.set_title("Feature Importance (XGBoost)")
        ax.set_xlabel("Mean importance score")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Could not plot feature importance: {e}")


def _plot_calibration(y_true, y_proba):
    """Reliability diagram for each class."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = ["Away win", "Draw", "Home win"]

    for i, (ax, label) in enumerate(zip(axes, labels)):
        y_bin = (y_true == i).astype(int)
        prob_true, prob_pred = calibration_curve(y_bin, y_proba[:, i], n_bins=10)
        ax.plot(prob_pred, prob_true, marker="o", label="Model", color="#185FA5")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
        ax.set_title(f"Calibration — {label}")
        ax.set_xlabel("Mean predicted prob")
        ax.set_ylabel("Fraction of positives")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "calibration_curves.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    data = pd.read_csv("data/full_features.csv", parse_dates=["Date"])
    evaluate_outcome_model(data)
