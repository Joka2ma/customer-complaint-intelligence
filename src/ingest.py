import logging
from typing import Any

import httpx
import polars as pl
import psycopg
from rich.console import Console
from rich.table import Table

from src.config import settings

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)

HF_HOST = "https://huggingface.co"
HF_SPLITS = [
    "/api/datasets/PolyAI/banking77/parquet/default/train",
    "/api/datasets/PolyAI/banking77/parquet/default/test",
]


def fetch_complaints_data(limit: int | None = None) -> list[dict[str, Any]]:
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be greater than zero")

    frames: list[pl.DataFrame] = []
    for path in HF_SPLITS:
        response = httpx.get(HF_HOST + path, timeout=20.0)
        response.raise_for_status()
        parquet_url = response.json()[0]
        frames.append(pl.read_parquet(parquet_url))

    df = pl.concat(frames)

    return df.to_dicts()


def clean_complaints(raw_rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not raw_rows:
        return pl.DataFrame(schema={"clean_text": pl.Utf8, "label": pl.Int64})
    df = pl.DataFrame(raw_rows)

    return (
        df.filter(pl.col("text").is_not_null() & pl.col("label").is_not_null())
        .with_columns(
            pl.col("text")
            .str.replace_all("\n", " ", literal=True)
            .str.replace_all("\t", " ", literal=True)
            .str.replace_all("  ", "", literal=True)
            .str.strip_chars()
            .alias("clean_text"),
            pl.col("label").cast(pl.Int64),
        )
        .filter(pl.col("clean_text").str.len_chars() >= 15)
        .select("clean_text", "label")
    )


def save_to_postgres(cleaned_df: pl.DataFrame) -> int:
    if len(cleaned_df) == 0:
        return 0

    insert_sql = """
        INSERT INTO bronze.complaints_raw(clean_text,label)
        VALUES (%s,%s)
        ON CONFLICT (complaint_id) DO NOTHING;
    """
    inserted = 0

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            for clean_text, label in cleaned_df.iter_rows():
                cur.execute(insert_sql, (clean_text, int(label)))
                inserted += cur.rowcount
        conn.commit()
    return inserted


def lambda_handler(
    event: dict[str, Any] | None = None, context: Any = None
) -> dict[str, Any]:
    event = event or {}
    limit = event.get("limit")

    logger.info("fetching banking complaints (limit=%s)...", limit)
    raw_rows = fetch_complaints_data(limit=int(limit) if limit is not None else None)
    cleaned_df = clean_complaints(raw_rows)
    inserted_count = save_to_postgres(cleaned_df)

    logger.info(
        "Inserted %d new complaints into bronze.complaints_raw.", inserted_count
    )

    return {
        "statusCode": 200,
        "fetched_count": len(raw_rows),
        "cleaned_count": len(cleaned_df),
        "inserted_count": inserted_count,
    }


if __name__ == "__main__":
    console = Console()
    result = lambda_handler()

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for key, value in result.items():
        table.add_row(str(key), str(value))
    console.print(table)
