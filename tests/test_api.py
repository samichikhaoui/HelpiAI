
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from google import genai

import api

from database import storage, vector_store
from services import indexing, retrieval, rag


@pytest.fixture
def client(tmp_path, monkeypatch):

    db_path = tmp_path / "test.db"

    monkeypatch.setattr(storage, "DB_PATH", db_path)

    monkeypatch.setattr(
        api,
        "list_documents",
        partial(vector_store.list_documents, db_path=db_path)
    )

    monkeypatch.setattr(
        api,
        "load_chunks",
        partial(vector_store.load_chunks, db_path=db_path)
    )

    monkeypatch.setattr(
        indexing,
        "save_chunks",
        partial(vector_store.save_chunks, db_path=db_path)
    )

    monkeypatch.setattr(
        retrieval,
        "load_chunks",
        partial(vector_store.load_chunks, db_path=db_path)
    )

    def block_live_api(*args, **kwargs):
        pytest.fail("Live Gemini API calls are not allowed in tests.")

    monkeypatch.setattr(genai, "Client", block_live_api)

    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def saved_dataset(client):

    df = pd.DataFrame({
        "temperature": [23.0] * 18 + [75.0, 90.0],
        "power_consumption": [120.0] * 18 + [500.0, 650.0],
        "status": ["normal"] * 18 + ["warning"] * 2
    })

    response = client.post(
        "/datasets",
        files={
            "file": (
                "test.csv",
                df.to_csv(index=False).encode(),
                "text/csv"
            )
        }
    )

    assert response.status_code == 201

    return "test.csv"


def fake_embedding(text, task_type=None):

    vector = np.zeros(768, dtype=np.float32)

    if "fastapi" in text.lower():
        vector[0] = 1.0

    elif "sqlite" in text.lower():
        vector[1] = 1.0

    else:
        vector[2] = 1.0

    return vector.tolist()


@pytest.fixture
def indexed_document(client, monkeypatch):

    monkeypatch.setattr(
        indexing,
        "embed_text",
        fake_embedding
    )

    monkeypatch.setattr(
        retrieval,
        "embed_text",
        fake_embedding
    )

    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "rag_demo.pdf"
    )

    response = client.post(
        "/documents",
        files={
            "file": (
                "rag_demo.pdf",
                pdf_path.read_bytes(),
                "application/pdf"
            )
        }
    )

    assert response.status_code == 201

    return response.json()


# System

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Datasets

def test_dataset_lifecycle(client, saved_dataset):

    response = client.get("/datasets")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["name"] == saved_dataset

    response = client.get(f"/datasets/{saved_dataset}")

    assert response.status_code == 200
    assert len(response.json()["rows"]) == 20

    response = client.delete(f"/datasets/{saved_dataset}")

    assert response.status_code == 200

    response = client.get(f"/datasets/{saved_dataset}")

    assert response.status_code == 404


def test_duplicate_dataset(client, saved_dataset):

    response = client.post(
        "/datasets",
        files={
            "file": (
                saved_dataset,
                b"temperature\n23.5\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 409


def test_invalid_dataset_file(client):

    response = client.post(
        "/datasets",
        files={
            "file": (
                "invalid.txt",
                b"Invalid file",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_unknown_dataset(client):

    response = client.get("/datasets/unknown.csv")

    assert response.status_code == 404


# Assistant

def test_general_chat(client, monkeypatch):

    def fake_response(prompt, history=None, dataset_context=None):

        assert prompt == "What is your name?"
        assert dataset_context is None

        return "My name is HelpiAI."

    monkeypatch.setattr(
        api,
        "generate_response",
        fake_response
    )

    response = client.post(
        "/chat",
        json={
            "message": "What is your name?",
            "history": [],
            "dataset_name": None
        }
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "My name is HelpiAI."
    }


def test_dataset_chat(client, saved_dataset, monkeypatch):

    def fake_response(prompt, history=None, dataset_context=None):

        assert dataset_context["dataset_name"] == saved_dataset
        assert dataset_context["summary"]["rows"] == 20

        return "The dataset contains 20 rows."

    monkeypatch.setattr(
        api,
        "generate_response",
        fake_response
    )

    response = client.post(
        "/chat",
        json={
            "message": "How many rows are there?",
            "dataset_name": saved_dataset
        }
    )

    assert response.status_code == 200
    assert "20 rows" in response.json()["answer"]


def test_empty_chat_message(client):

    response = client.post(
        "/chat",
        json={"message": " "}
    )

    assert response.status_code == 422


# Documents and RAG

def test_document_upload_and_listing(client, indexed_document):

    assert indexed_document["pages"] == 3
    assert indexed_document["chunks"] == 3

    response = client.get("/documents")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0] == indexed_document


def test_document_question(client, indexed_document, monkeypatch):

    def fake_response(prompt, document_context=None, **kwargs):

        passages = document_context["passages"]

        assert len(passages) == 1
        assert passages[0]["page"] == 1
        assert "FastAPI" in passages[0]["text"]

        return "FastAPI is used to develop REST APIs."

    monkeypatch.setattr(
        rag,
        "generate_response",
        fake_response
    )

    response = client.post(
        "/documents/ask",
        json={
            "question": "What is FastAPI?",
            "document_name": "rag_demo.pdf",
            "top_k": 1
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert "FastAPI" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["page"] == 1


def test_unknown_document(client):

    response = client.post(
        "/documents/ask",
        json={
            "question": "Summarize this document.",
            "document_name": "unknown.pdf"
        }
    )

    assert response.status_code == 404


# Data Agent

def test_agent_endpoint(client, saved_dataset, monkeypatch):

    def fake_agent(question, dataset_name):

        assert dataset_name == saved_dataset

        return {
            "answer": "The filtered mean is 82.5.",
            "tool_calls": [
                {
                    "name": "calculate_filtered_mean",
                    "arguments": {
                        "column": "temperature",
                        "filter_column": "status",
                        "filter_value": "warning"
                    },
                    "result": {
                        "mean": 82.5,
                        "matching_rows": 2
                    }
                }
            ]
        }

    monkeypatch.setattr(
        api,
        "run_agent",
        fake_agent
    )

    response = client.post(
        "/agent/run",
        json={
            "question": "Calculate the average warning temperature.",
            "dataset_name": saved_dataset
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result["tool_calls"]) == 1

    assert result["tool_calls"][0]["name"] == (
        "calculate_filtered_mean"
    )

    assert result["tool_calls"][0]["result"]["mean"] == 82.5


# Machine Learning

def test_anomaly_detection_endpoint(client, saved_dataset):

    response = client.post(
        "/anomalies/run",
        json={
            "dataset_name": saved_dataset,
            "columns": [
                "temperature",
                "power_consumption"
            ],
            "contamination": 0.1
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_rows"] == 20
    assert result["analyzed_rows"] == 20
    assert result["anomaly_count"] == 2

    anomalies = [
        row["temperature"]
        for row in result["results"]
        if row["is_anomaly"]
    ]

    assert set(anomalies) == {75.0, 90.0}


def test_invalid_anomaly_column(client, saved_dataset):

    response = client.post(
        "/anomalies/run",
        json={
            "dataset_name": saved_dataset,
            "columns": ["status"],
            "contamination": 0.1
        }
    )

    assert response.status_code == 400
