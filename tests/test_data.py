from io import BytesIO
from unittest.mock import patch

import pandas as pd

from training.data import prepare_listings, read_listings, split_by_listing


def test_read_and_prepare_listings(monkeypatch):
    csv = b"listing_id,price\n001,100\n001,100\n,80\n002,0\n003,-5\n004,125\n"
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "listings.csv")

    with patch("training.data.load_dotenv"), patch("training.data.boto3.client") as client:
        s3 = client.return_value
        s3.get_object.return_value = {"Body": BytesIO(csv)}
        raw = read_listings()

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    listings = prepare_listings(raw)
    assert listings["listing_id"].tolist() == ["001", "004"]
    assert listings["price"].tolist() == [100, 125]


def test_split_by_listing():
    # У каждого объявления есть две даты выгрузки
    listings = pd.DataFrame({"listing_id": ["1", "2", "3", "4", "5"] * 2})
    train, test = split_by_listing(listings)

    assert len(train) == 8
    assert len(test) == 2
    assert set(train["listing_id"]).isdisjoint(test["listing_id"])
