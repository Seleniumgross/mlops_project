import os
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import GroupShuffleSplit


def read_listings():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def prepare_listings(raw):
    listings = raw.drop_duplicates()
    return listings.loc[listings["listing_id"].notna() & listings["price"].gt(0)].copy()


def split_by_listing(listings):
    # Все даты одного объявления должны попасть в одну выборку
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(listings, groups=listings["listing_id"]))
    return listings.iloc[train_idx], listings.iloc[test_idx]
