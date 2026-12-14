
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from database.storage import init_database, get_datasets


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


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/datasets", response_model=list[DatasetInfo])
def list_datasets():
    datasets = get_datasets()
    return datasets.to_dict(orient="records")
