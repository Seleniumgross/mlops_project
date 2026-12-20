import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    project = Path(__file__).resolve().parents[1]
    path = Path(os.getenv("MODEL_PATH", project / "artifacts" / "model.pkl"))
    with path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Цена аренды", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing) -> dict[str, float]:
    row = pd.DataFrame([listing.model_dump()])
    price = app.state.pipeline.predict(row)[0]
    return {"predicted_price": round(float(price), 2)}
