from sklearn.metrics import classification_report, roc_auc_score


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    """
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred)
    roc = roc_auc_score(y_test, y_probs)

    return report, roc
