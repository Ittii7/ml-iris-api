from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient

from app.main import app

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "iris.joblib"
client = TestClient(app)


def _ensure_model():
    if not MODEL_PATH.exists():
        subprocess.run([sys.executable, "-m", "scripts.train"], check=True)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict():
    _ensure_model()
    r = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )
    assert r.status_code == 200
    assert r.json()["species"] in {"setosa", "versicolor", "virginica"}