import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.api import app
from training.model import FEATURES, NUMERIC, make_pipeline, save_pipeline


@pytest.fixture
def listing():
    path = Path(__file__).resolve().parents[1] / "api" / "example.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def pipeline(listing):
    train = pd.DataFrame([listing] * 4)
    train["accommodates"] = [1, 2, 4, 6]
    train["beds"] = [1, 2, 3, np.nan]

    model = make_pipeline()
    # На четырёх строках с исходным ограничением в 20 дерево не разделится
    model.set_params(tree__min_samples_leaf=1)
    model.fit(train[FEATURES], [80, 120, 180, 240])
    return model


def test_transform_and_predict(pipeline, listing):
    new = listing.copy()
    new["beds"] = None
    new["neighbourhood_cleansed"] = "Новый район"
    rows = pd.DataFrame([listing, new])

    transformed = pipeline.named_steps["preprocess"].transform(rows)
    assert transformed[1, NUMERIC.index("beds")] == 2
    # В обучении был только Camden. Для нового района его индикатор равен нулю
    assert transformed[0, len(NUMERIC)] == 1
    assert transformed[1, len(NUMERIC)] == 0

    predicted = pipeline.predict(rows)
    assert len(predicted) == len(rows)
    assert np.isfinite(predicted).all()


def test_save_and_load(pipeline, listing, tmp_path):
    rows = pd.DataFrame([listing, {**listing, "accommodates": 6, "beds": 3}])
    before = pipeline.predict(rows)
    path = tmp_path / "models" / "model.pkl"
    save_pipeline(pipeline, path)

    with path.open("rb") as file:
        loaded = pickle.load(file)
    np.testing.assert_array_equal(loaded.predict(rows), before)


@pytest.fixture
def client(pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_pipeline(pipeline, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, pipeline, listing):
    expected = pipeline.predict(pd.DataFrame([listing]))[0]
    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"predicted_price": round(float(expected), 2)}


def test_invalid_accommodates(client, listing):
    listing["accommodates"] = 0
    response = client.post("/predict", json=listing)
    assert response.status_code == 422
