
import json

from services.retrieval import search_document
from services.llm import generate_response


def answer_document_question(
    question: str,
    document_name: str,
    top_k: int = 3
) -> dict:

    results = search_document(
        question,
        document_name,
        top_k=top_k
    )

    if not results:
        return {
            "answer": "No indexed content found for this document.",
            "sources": []
        }

    context = {
        "document_name": document_name,
        "passages": [
            {
                "page": result["page"],
                "chunk_id": result["chunk_id"],
                "text": result["text"]
            }
            for result in results
        ]
    }

    answer = generate_response(
        prompt=question,
        document_context=context
    )

    sources = [
        {
            "document_name": result["document_name"],
            "page": result["page"],
            "chunk_id": result["chunk_id"],
            "score": round(result["score"], 4),
            "text": result["text"]
        }
        for result in results
    ]

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    result = answer_document_question(
        question="How can I build a backend server?",
        document_name="rag_demo.pdf",
        top_k=1
    )

    print(json.dumps(result, indent=4, ensure_ascii=False))
