from sklearn.model_selection import train_test_split

from src.data.load_data import load_data
from src.features.imbalance import apply_smote
from src.features.preprocess import scale_amount
from src.models.evaluate import evaluate_model
from src.models.save import save_model, save_scaler
from src.models.train import train_random_forest
from src.reports.metrics import save_metrics
from src.reports.plots import (
    save_confusion_matrix,
    save_precision_recall_curve,
    save_roc_curve,
)


def run_pipeline():

    # 1. Load data
    df = load_data("data/raw/creditcard.csv")

    # 2. Split features / target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4. Scaling
    X_train, X_test, scaler = scale_amount(X_train, X_test)

    # 5. SMOTE
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # 6. Train model
    model = train_random_forest(X_train_res, y_train_res)

    # 7. Evaluate
    report, roc = evaluate_model(model, X_test, y_test)

    print("Classification Report:\n", report)
    print("ROC-AUC:", roc)

    # 8. Save artifacts
    save_model(model)
    save_scaler(scaler)

    # 9. Save reports
    save_confusion_matrix(model, X_test, y_test)
    save_roc_curve(model, X_test, y_test)
    save_precision_recall_curve(model, X_test, y_test)

    save_metrics(model, X_test, y_test)


if __name__ == "__main__":
    run_pipeline()
