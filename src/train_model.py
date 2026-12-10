import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psycopg
from fastembed import TextEmbedding
from rich.console import Console
from rich.table import Table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import ROOT_DIR, settings

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s| %(message)s "
)

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "intent_classifier.pkl"


def load_training_data(source: str | Path | None = None) -> pl.DataFrame:
    """Load gold ML features from the database or from local file(eg parquet, csv) or from s3 bucket"""
    if source:
        logger.info("Loading training data from external source: %s", source)
        if str(source).endswith(".parquet"):
            return pl.read_parquet(source)
        return pl.read_csv(source)

    logger.info("Loading gold training training features from database(PostgreSQL)")

    query = """
        SELECT text_feature,target_intent,dataset_split
        FROM analytics_gold.ml_training_features;
    """

    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    return pl.DataFrame(rows, schema=["text_feature", "target_intent", "dataset_split"])


def embed_texts(texts: list[str], model_name: str = DEFAULT_EMBEDDER) -> np.ndarray:
    if not texts:
        raise ValueError("Cannot embed an empty list of texts.")

    embedder = TextEmbedding(model_name=model_name)
    embeddings = list(embedder.embed(texts))
    return np.asarray(embeddings, dtype=np.float32)


def train_classifier(x_train: np.ndarray, y_train: list[str]) -> LogisticRegression:
    if len(x_train) == 0 or len(y_train) == 0:
        raise ValueError("Training data cannot be empty.")
    clf = LogisticRegression(alpha=0.2, max_iter=1000, random_state=42)
    clf.fit(x_train, y_train)
    return clf


def evaluate_classifier(
    clf: LogisticRegression, x_val: np.ndarray, y_val: list[str]
) -> dict[str, float]:
    preds = clf.predict(x_val)
    report = classification_report(y_val, preds, zero_division=0)
    logger.info("Validation Classification Report: \n%s", report)

    return {
        "accuracy": float(accuracy_score(y_val, preds)),
        "precision_macro": float(
            precision_score(y_val, preds, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_val, preds, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_val, preds, average="macro", zero_division=0)),
    }


def save_model_artifact(
    clf: LogisticRegression,
    embedder_name: str = DEFAULT_EMBEDDER,
    output_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact: dict[str, Any] = {
        "embedder_name": embedder_name,
        "classifier": clf,
    }

    with output_path.open("wb") as f:
        pickle.dump(artifact, f)
    logger.info("Saved trained model artifact to %s", output_path)
    return output_path


def run_training_pipeline(source: str | None = None) -> dict[str, float]:
    df = load_training_data(source=source)

    if len(df) == 0:
        raise ValueError(
            "Loaded dataset is empty. Run 'make ingest && make dbt' first."
        )
    train_df = df.filter(pl.col("dataset_split") == "train")
    val_df = df.filter(pl.col("dataset_split") == "test")

    logger.info(
        "Encoding %d train and %d validation texts ...", len(train_df), len(val_df)
    )
    x_train = embed_texts(train_df["text_feature"].to_list())
    y_train = train_df["target_intent"].to_list()

    x_val = embed_texts(val_df["text_feature"].to_list())
    y_val = val_df["target_intent"].to_list()

    clf = train_classifier(x_train, y_train)
    metrics = evaluate_classifier(clf, x_val, y_val)
    save_model_artifact(clf)
    return metrics


if __name__ == "__main__":
    console = Console()
    metrics = run_training_pipeline()

    table = Table(title="Intent Classifier Evaluation (77 Classes)")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="green")
    for metric_name, score in metrics.items():
        table.add_row(metric_name, f"{score:.4f}")
    console.print(table)
