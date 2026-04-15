import os

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    precision_recall_curve,
)


def save_confusion_matrix(
    model, X_test, y_test, path="reports/figures/confusion_matrix.png"
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.title("Confusion Matrix")
    plt.savefig(path)
    plt.close()


def save_roc_curve(model, X_test, y_test, path="reports/figures/roc_curve.png"):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title("ROC Curve")
    plt.savefig(path)
    plt.close()


def save_precision_recall_curve(
    model, X_test, y_test, path="reports/figures/pr_curve.png"
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    y_probs = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_probs)

    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.savefig(path)
    plt.close()
