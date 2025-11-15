from functools import lru_cache
from pathlib import Path
from typing import List

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "iris.joblib"
SPECIES = ["setosa", "versicolor", "virginica"]


@lru_cache
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python -m scripts.train"
        )
    return joblib.load(MODEL_PATH)


def predict(features: List[float]) -> str:
    model = load_model()
    X = np.array([features], dtype=float)
    pred_idx = int(model.predict(X)[0])
    return SPECIES[pred_idx]
