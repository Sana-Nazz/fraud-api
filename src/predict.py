import warnings

import joblib
import pandas as pd
import sklearn


def load_model(path):
    # SECURITY: load only your own model files
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run: python -m src.train")
    bundle = joblib.load(path)
    trained = bundle["metadata"]["versions"]["scikit-learn"]
    if trained != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {trained}, running {sklearn.__version__}")
    return bundle


def predict_one(bundle, record: dict, threshold: float):
    features = bundle["metadata"]["features"]
    row = pd.DataFrame([record])[features]
    proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return proba, "fraud" if proba >= threshold else "legitimate"
