import os

import joblib


def save_model(model, path="../models/random_forest.pkl"):
    """
    Save trained model
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def save_scaler(scaler, path="../models/scaler.pkl"):
    """
    Save scaler object
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)
