import psycopg
import pytest

from src.config import settings


@pytest.fixture
def sample_raw_complaints():
    return [
        {"text": "  I am still waiting\n  on my card?  ", "label": 11},
        {"text": "Too short", "label": 11}, 
        {"text": None, "label": 11}, 
    ]


@pytest.fixture
def valid_single_complaint():
    return [
        {
            "text": "My transfer has been stuck pending for three days.",
            "label": 27,
        }
    ]

@pytest.fixture

def db_conn():
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE bronze.complaints_raw")
        conn.commit()
        yield conn
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE bronze.complaints_raw")