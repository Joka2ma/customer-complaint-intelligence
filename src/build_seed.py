from pathlib import Path

import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT_DIR / "transform" / "seeds" / "intent_lookup.csv"


def transform_seed_file(seed_path: Path = SEED_PATH) -> pl.DataFrame:
    df = pl.read_csv(seed_path, separator="\t").rename(
        {"label": "label_id", "intent (category)": "intent_name"}
    )

    cleaned = df.with_columns(
        pl.col("label_id").cast(pl.Int64),
        pl.col("intent_name").str.strip_chars(),
    )

    cleaned.write_csv(seed_path)
    return cleaned


if __name__ == "__main__":
    transform_seed_file()
