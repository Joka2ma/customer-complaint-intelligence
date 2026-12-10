import pickle
from pathlib import Path

import numpy as np
import pytest

from src.train_model import (
    evaluate_classifier,
    load_training_data,
    save_model_artifact,
    train_classifier,
)


def test_train_and_evaluate_classifier():
    # Arrange

    x_train = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    y_train = ["card_arrival", "card_arrival", "cancel_transfer", "cancel_transfer"]
    x_val = np.array([[0.95, 0.05], [0.05, 0.95]])
    y_val = ["card_arrival", "cancel_transfer"]

    # Act

    clf = train_classifier(x_train, y_train)
    metrics = evaluate_classifier(clf, x_val, y_val)

    # Assert

    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert "precision_macro" in metrics
    assert "recall_macro" in metrics


def test_train_classifier_fails_fast_on_empty_data():

    # Arrange

    empty_x = np.empty((0, 2))
    empty_y: list[str] = []

    # Act & Assert

    with pytest.raises(ValueError, match="Training data cannot be empty"):
        train_classifier(empty_x, empty_y)


def test_load_training_data_from_file_or_url(tmp_path: Path):
    # Arrange

    csv_file = tmp_path / "features.csv"
    csv_file.write_text(
        "text_feature,target_intent,dataset_split\n"
        "Where is my card?,card_arrival,train\n"
        "Cancel my transfer, cancel_transfer,test\n"
    )

    # Act

    df = load_training_data(csv_file)

    # assert

    assert len(df) == 2
    assert set(df.columns) >= {"text_feature", "target_intent", "dataset_split"}


def test_save_model_artificat_writes_pickle(tmp_path: Path):

    # Arrange

    x_train = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_train = ["card_arrival", "cancel_transfer"]
    clf = train_classifier(x_train, y_train)
    artifact_path = tmp_path / "models" / "test_model.pkl"

    # Act

    saved_path = save_model_artifact(
        clf, embedder_name="BAAI/bge-small-en-v1.5", output_path=artifact_path
    )

    # Assert
    assert saved_path.exists()
    with saved_path.open("rb") as f:
        loaded = pickle.load(f)
    assert loaded["embedder_name"] == "BAAI/bge-small-en-v1.5"
    assert hasattr(loaded["classifier"], "predict")
