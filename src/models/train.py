from sklearn.ensemble import RandomForestClassifier


def train_random_forest(X, y):
    """
    Train Random Forest model
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    model.fit(X, y)
    return model
