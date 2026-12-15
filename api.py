
import json
from io import BytesIO
from contextlib import asynccontextmanager
from typing import Literal, Any

import pandas as pd
from fastapi import FastAPI, UploadFile, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from pypdf.errors import PdfReadError

from services.analytics import load_dataset
from services.llm import generate_response
from services.dataset_context import build_dataset_context
from services.indexing import index_document
from services.rag import answer_document_question
from services.agent import run_agent
from services.anomaly_detection import detect_anomalies

from database.vector_store import load_chunks, list_documents

from database.storage import (
    init_database,
    get_datasets,
    save_dataset,
    read_dataset,
    delete_dataset,
    dataset_exists
)


MAX_FILE_SIZE = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    yield


app = FastAPI(
    title="HelpiAI API",
    description="Backend for the HelpiAI workspace.",
    version="0.1.0",
    lifespan=lifespan
)


class DatasetInfo(BaseModel):
    name: str
    row_count: int


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000)

    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=6
    )

    dataset_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255
    )


class ChatResponse(BaseModel):
    answer: str


class DocumentInfo(BaseModel):
    document_name: str
    pages: int
    chunks: int


class DocumentQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    document_name: str = Field(min_length=1, max_length=255)
    top_k: int = Field(default=3, ge=1, le=5)


class DocumentSource(BaseModel):
    document_name: str
    page: int
    chunk_id: int
    score: float
    text: str


class DocumentAnswer(BaseModel):
    answer: str
    sources: list[DocumentSource]


class AgentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    dataset_name: str = Field(min_length=1, max_length=255)


class AgentToolCall(BaseModel):
    name: str
    arguments: Any
    result: dict[str, Any]


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[AgentToolCall]


class AnomalyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    dataset_name: str = Field(min_length=1, max_length=255)
    columns: list[str] | None = None

    contamination: float = Field(
        default=0.1,
        gt=0,
        le=0.5
    )


class AnomalyResponse(BaseModel):
    dataset_name: str
    features: list[str]
    total_rows: int
    analyzed_rows: int
    skipped_rows: int
    anomaly_count: int
    contamination: float
    results: list[dict[str, Any]]


def handle_ai_error(exc: Exception):

    status = getattr(exc, "status_code", None)
    status = status or getattr(exc, "code", None)

    if status == 429:
        raise HTTPException(
            status_code=429,
            detail="Gemini rate limit reached. Try again later."
        ) from None

    if status == 503:
        raise HTTPException(
            status_code=503,
            detail="Gemini is temporarily unavailable."
        ) from None

    raise HTTPException(
        status_code=502,
        detail="Unable to complete the AI request."
    ) from None


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok"}


@app.get(
    "/datasets",
    response_model=list[DatasetInfo],
    tags=["Datasets"]
)
def list_datasets():

    datasets = get_datasets()

    return datasets.to_dict(orient="records")


@app.post(
    "/datasets",
    response_model=DatasetInfo,
    status_code=201,
    tags=["Datasets"]
)
def upload_dataset(file: UploadFile):

    name = file.filename or ""

    if not name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    if "/" in name or "\\" in name:
        raise HTTPException(
            status_code=400,
            detail="Invalid file name."
        )

    if dataset_exists(name):
        raise HTTPException(
            status_code=409,
            detail="Dataset already exists."
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    try:
        df = load_dataset(BytesIO(content))

    except (ValueError, UnicodeError, pd.errors.ParserError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read the CSV file."
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The dataset is empty."
        )

    save_dataset(df, name)

    return {
        "name": name,
        "row_count": len(df)
    }


@app.get("/datasets/{name}", tags=["Datasets"])
def get_dataset(name: str):

    if not dataset_exists(name):
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    df = read_dataset(name)

    return {
        "name": name,
        "columns": df.columns.tolist(),
        "rows": json.loads(
            df.to_json(orient="records", double_precision=15)
        )
    }


@app.delete("/datasets/{name}", tags=["Datasets"])
def remove_dataset(name: str):

    if not delete_dataset(name):
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    return {"message": "Dataset deleted."}


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["AI"]
)
def chat(request: ChatRequest):

    dataset_context = None

    if request.dataset_name is not None:

        if not dataset_exists(request.dataset_name):
            raise HTTPException(
                status_code=404,
                detail="Dataset not found."
            )

        dataset_context = build_dataset_context(
            request.dataset_name
        )

    try:
        answer = generate_response(
            prompt=request.message,
            history=[
                message.model_dump()
                for message in request.history
            ],
            dataset_context=dataset_context
        )

    except Exception as exc:
        handle_ai_error(exc)

    return ChatResponse(answer=answer)


@app.get(
    "/documents",
    response_model=list[DocumentInfo],
    tags=["Documents"]
)
def get_documents():

    return list_documents()


@app.post(
    "/documents",
    response_model=DocumentInfo,
    status_code=201,
    tags=["Documents"]
)
def upload_document(file: UploadFile):

    name = file.filename or ""

    if not name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    if "/" in name or "\\" in name or len(name) > 255:
        raise HTTPException(
            status_code=400,
            detail="Invalid file name."
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    try:
        result = index_document(name, content)

    except PdfReadError:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the PDF file."
        ) from None

    except ValueError as exc:

        if str(exc) in (
            "No readable text found in the PDF.",
            "Document contains too many chunks."
        ):
            raise HTTPException(
                status_code=400,
                detail=str(exc)
            ) from None

        handle_ai_error(exc)

    except Exception as exc:
        handle_ai_error(exc)

    return result


@app.post(
    "/documents/ask",
    response_model=DocumentAnswer,
    tags=["Documents"]
)
def ask_document(request: DocumentQuestion):

    if not load_chunks(request.document_name):
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    try:
        result = answer_document_question(
            question=request.question,
            document_name=request.document_name,
            top_k=request.top_k
        )

    except Exception as exc:
        handle_ai_error(exc)

    return result


@app.post(
    "/agent/run",
    response_model=AgentResponse,
    tags=["Agent"]
)
def execute_agent(request: AgentRequest):

    if not dataset_exists(request.dataset_name):
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    try:
        result = run_agent(
            question=request.question,
            dataset_name=request.dataset_name
        )

    except Exception as exc:
        handle_ai_error(exc)

    return result


@app.post(
    "/anomalies/run",
    response_model=AnomalyResponse,
    tags=["Machine Learning"]
)
def run_anomaly_detection(request: AnomalyRequest):

    if not dataset_exists(request.dataset_name):
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    df = read_dataset(
        request.dataset_name,
        limit=None
    )

    try:
        result = detect_anomalies(
            df=df,
            columns=request.columns,
            contamination=request.contamination
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from None

    result["results"] = json.loads(
        result["results"].to_json(
            orient="records",
            double_precision=15
        )
    )

    return {
        "dataset_name": request.dataset_name,
        **result
    }
