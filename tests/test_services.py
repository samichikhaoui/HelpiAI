
import numpy as np
import pandas as pd
import pytest

from services.analytics import (
    summarize_dataset,
    clean_dataset
)

from services.retrieval import (
    cosine_similarity,
    rank_chunks
)

from services.agent_tools import (
    get_category_counts,
    calculate_filtered_mean
)

from services.anomaly_detection import detect_anomalies


@pytest.fixture
def sample_dataset():

    return pd.DataFrame({
        "temperature": [23.5, 42.8, 45.6, None, 23.5],
        "status": [
            "normal",
            "warning",
            "warning",
            "normal",
            "normal"
        ]
    })


@pytest.fixture
def mock_dataset(monkeypatch, sample_dataset):

    monkeypatch.setattr(
        "services.agent_tools.load_full_dataset",
        lambda name: sample_dataset.copy()
    )


# Analytics

def test_summarize_dataset(sample_dataset):

    summary = summarize_dataset(sample_dataset)

    assert summary["rows"] == 5
    assert summary["columns"] == 2
    assert summary["missing_values"] == 1
    assert summary["duplicates"] == 1


def test_clean_dataset(sample_dataset):

    cleaned = clean_dataset(
        sample_dataset,
        remove_missing=True
    )

    assert len(cleaned) == 3
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.duplicated().sum() == 0
    assert len(sample_dataset) == 5


# Semantic search

def test_cosine_similarity():

    assert cosine_similarity(
        [1, 0], [1, 0]
    ) == pytest.approx(1.0)

    assert cosine_similarity(
        [1, 0], [0, 1]
    ) == pytest.approx(0.0)

    assert cosine_similarity(
        [1, 0], [-1, 0]
    ) == pytest.approx(-1.0)

    assert cosine_similarity(
        [0, 0], [1, 0]
    ) == pytest.approx(0.0)


def test_rank_chunks():

    chunks = [
        {
            "document_name": "test.pdf",
            "chunk_id": 1,
            "page": 1,
            "text": "Backend development",
            "embedding": [1.0, 0.0]
        },
        {
            "document_name": "test.pdf",
            "chunk_id": 2,
            "page": 2,
            "text": "Database management",
            "embedding": [0.8, 0.6]
        },
        {
            "document_name": "test.pdf",
            "chunk_id": 3,
            "page": 3,
            "text": "Football training",
            "embedding": [0.0, 1.0]
        }
    ]

    results = rank_chunks(
        [1.0, 0.0],
        chunks,
        top_k=2
    )

    assert len(results) == 2

    assert [
        result["chunk_id"] for result in results
    ] == [1, 2]


# Agent tools

def test_category_counts(mock_dataset):

    result = get_category_counts(
        "test.csv",
        "status"
    )

    counts = {
        item["value"]: item["count"]
        for item in result["counts"]
    }

    assert result["total_rows"] == 5
    assert counts["normal"] == 3
    assert counts["warning"] == 2


def test_filtered_mean(mock_dataset):

    result = calculate_filtered_mean(
        dataset_name="test.csv",
        column="temperature",
        filter_column="status",
        filter_value="warning"
    )

    assert result["matching_rows"] == 2
    assert result["mean"] == pytest.approx(44.2)


def test_filtered_mean_no_matches(mock_dataset):

    result = calculate_filtered_mean(
        dataset_name="test.csv",
        column="temperature",
        filter_column="status",
        filter_value="offline"
    )

    assert result["matching_rows"] == 0
    assert result["valid_values"] == 0
    assert result["mean"] is None


# Machine learning

def test_anomaly_detection():

    df = pd.DataFrame({
        "temperature": [23.0] * 18 + [75.0, 90.0],
        "power_consumption": [120.0] * 18 + [500.0, 650.0]
    })

    result = detect_anomalies(
        df,
        contamination=0.1
    )

    assert result["total_rows"] == 20
    assert result["analyzed_rows"] == 20
    assert result["anomaly_count"] == 2

    anomalies = result["results"]

    anomalies = anomalies[anomalies["is_anomaly"]]

    assert set(anomalies["temperature"]) == {
        75.0, 90.0
    }


def test_anomaly_invalid_column(sample_dataset):

    with pytest.raises(
        ValueError,
        match="Column must be numeric"
    ):

        detect_anomalies(
            sample_dataset,
            columns=["status"]
        )
