from unittest.mock import patch

import pytest

from src.ingest import (
    clean_complaints,
    fetch_complaints_data,
    lambda_handler,
    save_to_postgres,
)


def test_fetch_fails_fast_on_non_positive_limit():
    # Arrange

    invalid_limit = 0

    # Act & Assert
    with pytest.raises(ValueError, match="Limit must be greater than zero"):
        fetch_complaints_data(limit=invalid_limit)


def test_clean_complaints_with_polars(sample_raw_complaints):

    # Arrange  -> get data from conftest.py

    # Act

    df = clean_complaints(sample_raw_complaints)

    # Assert
    assert len(df) == 1
    assert df["clean_text"][0] == "I am still waiting on my card?"
    assert df["label"][0] == 11

@patch("src.ingest.save_to_postgres")
@patch("src.ingest.fetch_complaints_data")
def test_lambda_handler_returns_summary(mock_fetch, mock_save,valid_single_complaint):
    # Arrange

    mock_fetch.return_value = valid_single_complaint
    mock_save.return_value = 1
    event = {"limit": 1}

    # Act
    response = lambda_handler(event=event, context=None)

    # Assert
    assert response["statusCode"] == 200
    assert response["inserted_count"] == 1


def test_save_to_postgress_is_implemented(db_conn, sample_raw_complaints):
    # Arrange

    df = clean_complaints(sample_raw_complaints)

    # Act

    first_inserted = save_to_postgres(df)
    second_inserted = save_to_postgres(df)

    # Assert

    assert first_inserted == 1
    assert second_inserted == 0
