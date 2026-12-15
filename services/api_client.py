
import os
from urllib.parse import quote

import httpx


BASE_URL = os.getenv(
    "HELPIAI_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

TIMEOUT = 15.0


class APIError(Exception):
    pass


def send_request(method, path, timeout=TIMEOUT, **kwargs):

    try:
        response = httpx.request(
            method,
            f"{BASE_URL}{path}",
            timeout=timeout,
            **kwargs
        )

        response.raise_for_status()

    except httpx.TimeoutException as exc:
        raise APIError(
            "The backend took too long to respond."
        ) from exc

    except httpx.HTTPStatusError as exc:

        try:
            detail = exc.response.json().get(
                "detail", "Request failed."
            )
        except (ValueError, AttributeError):
            detail = "Request failed."

        raise APIError(
            f"{exc.response.status_code}: {detail}"
        ) from exc

    except httpx.RequestError as exc:
        raise APIError(
            "Unable to connect to the backend."
        ) from exc

    try:
        return response.json()

    except ValueError as exc:
        raise APIError("Invalid backend response.") from exc


def check_health():
    return send_request("GET", "/health")


def get_datasets():
    return send_request("GET", "/datasets")


def get_dataset(name):
    name = quote(name, safe="")
    return send_request("GET", f"/datasets/{name}")


def upload_dataset(name, content):

    files = {
        "file": (name, content, "text/csv")
    }

    return send_request("POST", "/datasets", files=files)


def delete_dataset(name):
    name = quote(name, safe="")
    return send_request("DELETE", f"/datasets/{name}")


def send_message(
    message: str,
    history=None,
    dataset_name=None
):
    return send_request(
        "POST",
        "/chat",
        json={
            "message": message,
            "history": history or [],
            "dataset_name": dataset_name
        },
        timeout=120.0
    )


def get_documents():
    return send_request("GET", "/documents")


def upload_document(name, content):

    files = {
        "file": (name, content, "application/pdf")
    }

    return send_request(
        "POST",
        "/documents",
        files=files,
        timeout=300.0
    )


def ask_document(
    question: str,
    document_name: str,
    top_k: int = 3
):
    return send_request(
        "POST",
        "/documents/ask",
        json={
            "question": question,
            "document_name": document_name,
            "top_k": top_k
        },
        timeout=120.0
    )


def run_agent(
    question: str,
    dataset_name: str
):
    return send_request(
        "POST",
        "/agent/run",
        json={
            "question": question,
            "dataset_name": dataset_name
        },
        timeout=180.0
    )


def run_anomaly_detection(
    dataset_name: str,
    columns: list[str] | None = None,
    contamination: float = 0.1
):
    return send_request(
        "POST",
        "/anomalies/run",
        json={
            "dataset_name": dataset_name,
            "columns": columns,
            "contamination": contamination
        },
        timeout=60.0
    )
