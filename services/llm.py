
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def generate_response(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    with genai.Client(api_key=api_key) as client:
        response = client.interactions.create(
            model=MODEL,
            input=prompt,
            store=False
        )

        return response.output_text or "No response generated."


if __name__ == "__main__":
    answer = generate_response(
        "Explain what a REST API is in two sentences."
    )

    print(answer)
