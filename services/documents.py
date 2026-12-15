
import sys
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


def extract_pdf_pages(content: bytes) -> list[dict]:
    reader = PdfReader(BytesIO(content))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    if not pages:
        raise ValueError("No readable text found in the PDF.")

    return pages


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 150
) -> list[dict]:

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    chunks = []

    for page in pages:

        text = " ".join(page["text"].split())
        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "page": page["page"],
                "text": text[start:end]
            })

            if end == len(text):
                break

            start = end - overlap

    return chunks


if __name__ == "__main__":
    path = Path(sys.argv[1])

    pages = extract_pdf_pages(path.read_bytes())
    chunks = chunk_pages(pages)

    print(f"Extracted pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        print(
            f"Chunk {chunk['chunk_id']} | "
            f"Page {chunk['page']} | "
            f"Length: {len(chunk['text'])} characters"
        )
