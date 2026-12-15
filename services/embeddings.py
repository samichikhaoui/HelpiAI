
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001"
)

EMBEDDING_DIMENSION = 768


def embed_text(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[float]:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    with genai.Client(api_key=api_key) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        if not response.embeddings:
            raise ValueError("No embedding generated.")

        return response.embeddings[0].values


if __name__ == "__main__":

    text = "Python is widely used for data analysis."

    vector = embed_text(text)

    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Embedding dimension: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")
