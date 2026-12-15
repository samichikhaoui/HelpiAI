
import sys
from pathlib import Path

from services.documents import extract_pdf_pages, chunk_pages
from services.embeddings import embed_text
from database.vector_store import save_chunks


MAX_CHUNKS = 30


def index_document(name: str, content: bytes) -> dict:

    pages = extract_pdf_pages(content)
    chunks = chunk_pages(pages)

    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Document contains too many chunks.")

    indexed_chunks = []

    for chunk in chunks:

        vector = embed_text(
            chunk["text"],
            task_type="RETRIEVAL_DOCUMENT"
        )

        indexed_chunks.append({
            **chunk,
            "embedding": vector
        })

    save_chunks(name, indexed_chunks)

    return {
        "document_name": name,
        "pages": len(pages),
        "chunks": len(indexed_chunks)
    }


if __name__ == "__main__":

    path = Path(sys.argv[1])

    result = index_document(
        path.name,
        path.read_bytes()
    )

    print(f"Document: {result['document_name']}")
    print(f"Extracted pages: {result['pages']}")
    print(f"Indexed chunks: {result['chunks']}")
    print("Document indexing completed.")
