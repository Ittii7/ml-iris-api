from fastapi import FastAPI

from .schemas import IrisIn, PredictionOut
from .service import load_model, predict as predict_service

app = FastAPI(title="Iris Classifier API", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.on_event("startup")
def _warmup():
    # モデルが無くても起動だけは通す
    try:
        load_model()
    except FileNotFoundError:
        pass


@app.post("/predict", response_model=PredictionOut)
def predict(payload: IrisIn) -> PredictionOut:
    features = [
        payload.sepal_length,
        payload.sepal_width,
        payload.petal_length,
        payload.petal_width,
    ]
    species = predict_service(features)
    return PredictionOut(species=species)