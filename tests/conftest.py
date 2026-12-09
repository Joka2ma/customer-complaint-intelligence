import pytest


@pytest.fixture
def sample_raw_complaints():
    return [
        {"text": "  I am still waiting\n  on my card?  ", "label": 11},
        {"text": "Too short", "label": 11},  # Dropped (< 15 chars)
        {"text": None, "label": 11},  # Dropped (null text)
    ]


@pytest.fixture
def valid_single_complaint():
    return [
        {
            "text": "My transfer has been stuck pending for three days.",
            "label": 27,
        }
    ]