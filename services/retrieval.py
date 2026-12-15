
import numpy as np

from database.vector_store import load_chunks
from services.embeddings import embed_text


def cosine_similarity(vector_a, vector_b) -> float:

    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)

    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Incompatible vector dimensions.")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = np.dot(a, b) / (norm_a * norm_b)

    return float(np.clip(similarity, -1.0, 1.0))


def rank_chunks(query_vector, chunks, top_k=3):

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    results = []

    for chunk in chunks:

        score = cosine_similarity(
            query_vector,
            chunk["embedding"]
        )

        results.append({
            "document_name": chunk["document_name"],
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


def search_document(
    question: str,
    document_name: str,
    top_k: int = 3
):

    chunks = load_chunks(document_name)

    if not chunks:
        return []

    query_vector = embed_text(
        question,
        task_type="RETRIEVAL_QUERY"
    )

    return rank_chunks(query_vector, chunks, top_k)


if __name__ == "__main__":

    query_vector = np.zeros(768)
    query_vector[0] = 1.0

    chunks = []

    for chunk_id, text, values in [
        (1, "Backend development with FastAPI.", [1.0, 0.0]),
        (2, "Database management with SQLite.", [0.8, 0.6]),
        (3, "Football training and tactics.", [0.0, 1.0])
    ]:

        vector = np.zeros(768)
        vector[:2] = values

        chunks.append({
            "document_name": "test.pdf",
            "chunk_id": chunk_id,
            "page": 1,
            "text": text,
            "embedding": vector
        })

    results = rank_chunks(
        query_vector,
        chunks,
        top_k=2
    )

    for result in results:
        print(
            f"Score: {result['score']:.4f} | "
            f"{result['text']}"
        )

    assert [r["chunk_id"] for r in results] == [1, 2]

    print("Retrieval test passed.")
