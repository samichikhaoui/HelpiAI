
import sqlite3
import hashlib
from pathlib import Path
from contextlib import closing

import pandas as pd

DB_PATH = Path(__file__).parent / "helpiai.db"


def init_database():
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
        df.to_sql(table_name, conn, if_exists="replace", index=False)

        conn.execute("""
            INSERT OR REPLACE INTO datasets
            (name, table_name, row_count)
            VALUES (?, ?, ?)
        """, (name, table_name, len(df)))

        conn.commit()


def get_datasets():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query("""
            SELECT name, row_count FROM datasets
        """, conn)


def read_dataset(name):
    table_name = get_table_name(name)

    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query(
            f'SELECT * FROM "{table_name}" LIMIT 100',
            conn
        )
