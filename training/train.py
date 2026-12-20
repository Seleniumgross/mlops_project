import os
from pathlib import Path

from training.data import prepare_listings, read_listings, split_by_listing
from training.model import FEATURES, make_pipeline, price_errors, save_pipeline


def main():
    raw = read_listings()
    listings = prepare_listings(raw)
    train, test = split_by_listing(listings)
    print(f"Строк из S3: {len(raw)}. После очистки: {len(listings)}")
    print(f"Обучение: {len(train)} строк. Тест: {len(test)} строк")

    pipeline = make_pipeline()
    pipeline.fit(train[FEATURES], train["price"])
    predicted = pipeline.predict(test[FEATURES])
    errors = price_errors(test["price"], predicted)
    print(f"MAE = {errors['MAE']:.2f}, RMSE = {errors['RMSE']:.2f}")

    project = Path(__file__).resolve().parents[1]
    path = Path(os.getenv("MODEL_PATH", project / "artifacts" / "model.pkl"))
    save_pipeline(pipeline, path)
    print(f"Модель сохранена в {path}")


if __name__ == "__main__":
    main()
