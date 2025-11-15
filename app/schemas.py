from pydantic import BaseModel, Field


class IrisIn(BaseModel):
    sepal_length: float = Field(..., ge=0, description="がく片の長さ(cm)")
    sepal_width: float = Field(..., ge=0, description="がく片の幅(cm)")
    petal_length: float = Field(..., ge=0, description="花弁の長さ(cm)")
    petal_width: float = Field(..., ge=0, description="花弁の幅(cm)")


class PredictionOut(BaseModel):
    species: str