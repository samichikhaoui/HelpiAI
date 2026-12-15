
import numpy as np
import pandas as pd
import pytest

from database import storage

from database.vector_store import (
    save_chunks,
    load_chunks,
    list_documents
)


@pytest.fixture
def temporary_database(tmp_path, monkeypatch):

    db_path = tmp_path / "test.db"

    monkeypatch.setattr(
        storage,
        "DB_PATH",
        db_path
    )

    storage.init_database()

    return db_path


@pytest.fixture
def sample_dataset():

    return pd.DataFrame({
        "temperature": [23.5, 42.8, 58.2],
        "status": ["normal", "warning", "critical"]
    })


def make_chunk(chunk_id, page, text):

    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 0.5

    return {
        "chunk_id": chunk_id,
        "page": page,
        "text": text,
        "embedding": vector
    }


# Dataset storage

def test_dataset_lifecycle(
    temporary_database,
    sample_dataset
):

    name = "test.csv"

    assert not storage.dataset_exists(name)

    storage.save_dataset(sample_dataset, name)

    assert storage.dataset_exists(name)

    loaded = storage.read_dataset(name, limit=None)

    pd.testing.assert_frame_equal(
        loaded,
        sample_dataset,
        check_dtype=False
    )

    datasets = storage.get_datasets()

    assert len(datasets) == 1
    assert datasets.iloc[0]["name"] == name
    assert datasets.iloc[0]["row_count"] == 3

    assert storage.delete_dataset(name)

    assert not storage.dataset_exists(name)
    assert storage.get_datasets().empty


def test_dataset_preview(
    temporary_database,
    sample_dataset
):

    storage.save_dataset(sample_dataset, "preview.csv")

    preview = storage.read_dataset(
        "preview.csv",
        limit=2
    )

    full_dataset = storage.read_dataset(
        "preview.csv",
        limit=None
    )

    assert len(preview) == 2
    assert len(full_dataset) == 3


def test_delete_unknown_dataset(temporary_database):

    assert not storage.delete_dataset("unknown.csv")


# Vector storage

def test_vector_storage(temporary_database):

    chunk = make_chunk(
        1,
        1,
        "Python is used for data analysis."
    )

    save_chunks(
        "test.pdf",
        [chunk],
        db_path=temporary_database
    )

    results = load_chunks(
        "test.pdf",
        db_path=temporary_database
    )

    assert len(results) == 1
    assert results[0]["document_name"] == "test.pdf"
    assert results[0]["page"] == 1
    assert results[0]["text"] == chunk["text"]

    np.testing.assert_array_equal(
        results[0]["embedding"],
        chunk["embedding"]
    )


def test_document_listing(temporary_database):

    chunks = [
        make_chunk(1, 1, "First passage"),
        make_chunk(2, 1, "Second passage"),
        make_chunk(3, 2, "Third passage")
    ]

    save_chunks(
        "test.pdf",
        chunks,
        db_path=temporary_database
    )

    documents = list_documents(
        db_path=temporary_database
    )

    assert len(documents) == 1

    assert documents[0] == {
        "document_name": "test.pdf",
        "pages": 2,
        "chunks": 3
    }


def test_document_reindexing(temporary_database):

    save_chunks(
        "test.pdf",
        [make_chunk(1, 1, "Original content")],
        db_path=temporary_database
    )

    save_chunks(
        "test.pdf",
        [make_chunk(1, 1, "Updated content")],
        db_path=temporary_database
    )

    results = load_chunks(
        "test.pdf",
        db_path=temporary_database
    )

    assert len(results) == 1
    assert results[0]["text"] == "Updated content"


def test_invalid_embedding(temporary_database):

    chunk = make_chunk(1, 1, "Test content")

    chunk["embedding"] = np.zeros(10)

    with pytest.raises(
        ValueError,
        match="Invalid embedding vector"
    ):

        save_chunks(
            "invalid.pdf",
            [chunk],
            db_path=temporary_database
        )

    assert list_documents(
        db_path=temporary_database
    ) == []
