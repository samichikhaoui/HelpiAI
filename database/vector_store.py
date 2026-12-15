
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from database.storage import DB_PATH


def create_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            document_name TEXT NOT NULL,
            chunk_id INTEGER NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            PRIMARY KEY (document_name, chunk_id)
        )
    """)


def save_chunks(document_name, chunks, db_path=DB_PATH):

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            create_table(conn)

            conn.execute(
                "DELETE FROM document_chunks WHERE document_name = ?",
                (document_name,)
            )

            for chunk in chunks:

                vector = np.asarray(
                    chunk["embedding"],
                    dtype="<f4"
                )

                if vector.shape != (768,) or not np.isfinite(vector).all():
                    raise ValueError("Invalid embedding vector.")

                conn.execute("""
                    INSERT INTO document_chunks
                    (document_name, chunk_id, page, text, embedding)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    document_name,
                    chunk["chunk_id"],
                    chunk["page"],
                    chunk["text"],
                    vector.tobytes()
                ))


def load_chunks(document_name, db_path=DB_PATH):

    with closing(sqlite3.connect(db_path)) as conn:

        create_table(conn)

        rows = conn.execute("""
            SELECT chunk_id, page, text, embedding
            FROM document_chunks
            WHERE document_name = ?
            ORDER BY chunk_id
        """, (document_name,)).fetchall()

    return [
        {
            "document_name": document_name,
            "chunk_id": row[0],
            "page": row[1],
            "text": row[2],
            "embedding": np.frombuffer(row[3], dtype="<f4")
        }
        for row in rows
    ]


def list_documents(db_path=DB_PATH):

    with closing(sqlite3.connect(db_path)) as conn:

        create_table(conn)

        rows = conn.execute("""
            SELECT
                document_name,
                COUNT(DISTINCT page),
                COUNT(*)
            FROM document_chunks
            GROUP BY document_name
            ORDER BY document_name
        """).fetchall()

    return [
        {
            "document_name": row[0],
            "pages": row[1],
            "chunks": row[2]
        }
        for row in rows
    ]


if __name__ == "__main__":

    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 0.5

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Python is used for data analysis.",
            "embedding": vector
        }
    ]

    with TemporaryDirectory() as directory:

        test_db = Path(directory) / "test.db"

        save_chunks("test.pdf", chunks, test_db)

        results = load_chunks("test.pdf", test_db)

        assert len(results) == 1
        assert np.array_equal(results[0]["embedding"], vector)

        documents = list_documents(test_db)

        assert len(documents) == 1
        assert documents[0]["document_name"] == "test.pdf"
        assert documents[0]["pages"] == 1
        assert documents[0]["chunks"] == 1

        print("Vector storage test passed.")
        print("Document listing test passed.")
