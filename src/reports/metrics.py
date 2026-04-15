import json
import os

from sklearn.metrics import classification_report, roc_auc_score


def save_metrics(model, X_test, y_test, path="reports/metrics/metrics.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_test, y_probs)

    metrics = {"classification_report": report, "roc_auc": roc_auc}

    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)
