
import os
import sqlite3
import hashlib
from pathlib import Path
from contextlib import closing

import pandas as pd


DB_PATH = Path(
    os.getenv(
        "HELPIAI_DB_PATH",
        str(Path(__file__).parent / "helpiai.db")
    )
)


def init_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                name TEXT PRIMARY KEY,
                table_name TEXT NOT NULL,
                row_count INTEGER NOT NULL
            )
        """)
        conn.commit()


def get_table_name(name):
    return "dataset_" + hashlib.sha256(name.encode()).hexdigest()


def save_dataset(df, name):
    table_name = get_table_name(name)

    with closing(sqlite3.connect(DB_PATH)) as conn:
        df.to_sql(
            table_name,
            conn,
            if_exists="replace",
            index=False
        )

        conn.execute("""
            INSERT OR REPLACE INTO datasets
            (name, table_name, row_count)
            VALUES (?, ?, ?)
        """, (name, table_name, len(df)))

        conn.commit()


def get_datasets():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query("""
            SELECT name, row_count
            FROM datasets
            ORDER BY name
        """, conn)


def dataset_exists(name):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        result = conn.execute(
            "SELECT 1 FROM datasets WHERE name = ?",
            (name,)
        ).fetchone()

        return result is not None


def read_dataset(name, limit=100):
    table_name = get_table_name(name)

    query = f'SELECT * FROM "{table_name}"'
    params = ()

    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query(
            query,
            conn,
            params=params
        )


def delete_dataset(name):
    table_name = get_table_name(name)

    with closing(sqlite3.connect(DB_PATH)) as conn:
        result = conn.execute(
            "DELETE FROM datasets WHERE name = ?",
            (name,)
        )

        if result.rowcount == 0:
            return False

        conn.execute(
            f'DROP TABLE IF EXISTS "{table_name}"'
        )

        conn.commit()

        return True
