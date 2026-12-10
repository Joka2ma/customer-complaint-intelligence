from pathlib import Path

import polars as pl

from src.build_seed import transform_seed_file


def test_transform_seed_file_creates_valid_csv(tmp_path: Path):
    # Arrange
    raw_tsv = tmp_path / "intent_lookup.csv"
    raw_tsv.write_text(
        "label\tintent (category)\n0\tactivate_my_card\n8\tcancel_transfer\n"
    )

    # Act

    result_df = transform_seed_file(seed_path=raw_tsv)
    reloaded = pl.read_csv(raw_tsv)

    # Assert

    assert len(result_df) == 2
    assert reloaded.columns == ["label_id", "intent_name"]
    assert reloaded["intent_name"].to_list() == ["activate_my_card", "cancel_transfer"]
