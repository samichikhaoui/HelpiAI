
import json

from database.storage import read_dataset, dataset_exists
from services.analytics import (
    summarize_dataset,
    numeric_statistics
)


def to_records(df):
    records = json.loads(
        df.to_json(orient="records", double_precision=15)
    )

    return [
        {
            key: value[:120] if isinstance(value, str) else value
            for key, value in row.items()
        }
        for row in records
    ]


def build_dataset_context(name: str) -> dict:

    if not dataset_exists(name):
        raise ValueError("Dataset not found.")

    df = read_dataset(name, limit=None)

    numeric = df.select_dtypes(include="number").iloc[:, :10]

    context = {
        "dataset_name": name,
        "columns": df.columns.tolist(),
        "summary": summarize_dataset(df),
        "statistics": {},
        "extremes": {},
        "preview": to_records(df.iloc[:10, :10])
    }

    if len(numeric.columns) > 0:

        context["statistics"] = json.loads(
            numeric_statistics(numeric).to_json()
        )

        for column in numeric.columns:

            values = numeric[column].dropna()

            if values.empty:
                continue

            min_index = values.idxmin()
            max_index = values.idxmax()

            context["extremes"][column] = {
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "min_row": to_records(
                    df.loc[[min_index]].iloc[:, :10]
                )[0],
                "max_row": to_records(
                    df.loc[[max_index]].iloc[:, :10]
                )[0]
            }

    return context


if __name__ == "__main__":
    context = build_dataset_context("sensor_data.csv")

    print(json.dumps(context, indent=4))
