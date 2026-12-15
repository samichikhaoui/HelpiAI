
import json

import numpy as np
import pandas as pd

from database.storage import read_dataset, dataset_exists


def load_full_dataset(dataset_name: str):

    if not dataset_exists(dataset_name):
        raise ValueError("Dataset not found.")

    return read_dataset(dataset_name, limit=None)


def get_category_counts(
    dataset_name: str,
    column: str
) -> dict:

    df = load_full_dataset(dataset_name)

    if column not in df.columns:
        raise ValueError("Column not found.")

    counts = df[column].value_counts(dropna=False)

    return {
        "dataset_name": dataset_name,
        "column": column,
        "total_rows": len(df),
        "total_categories": len(counts),
        "counts": [
            {
                "value": None if pd.isna(value) else str(value),
                "count": int(count)
            }
            for value, count in counts.head(20).items()
        ]
    }


def calculate_filtered_mean(
    dataset_name: str,
    column: str,
    filter_column: str,
    filter_value: str
) -> dict:

    df = load_full_dataset(dataset_name)

    if column not in df.columns:
        raise ValueError("Column not found.")

    if filter_column not in df.columns:
        raise ValueError("Filter column not found.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Column must be numeric.")

    mask = (
        df[filter_column]
        .astype("string")
        .eq(filter_value)
        .fillna(False)
    )

    filtered_df = df.loc[mask]

    values = filtered_df[column].dropna()
    values = values[np.isfinite(values)]

    return {
        "dataset_name": dataset_name,
        "column": column,
        "filter_column": filter_column,
        "filter_value": filter_value,
        "matching_rows": len(filtered_df),
        "valid_values": len(values),
        "mean": float(values.mean()) if not values.empty else None
    }


if __name__ == "__main__":

    counts = get_category_counts(
        dataset_name="sensor_data.csv",
        column="status"
    )

    result = calculate_filtered_mean(
        dataset_name="sensor_data.csv",
        column="temperature",
        filter_column="status",
        filter_value="warning"
    )

    print("Category counts:")
    print(json.dumps(counts, indent=4))

    print("\nFiltered mean:")
    print(json.dumps(result, indent=4))

    assert result["matching_rows"] == 2
    assert np.isclose(result["mean"], 44.2)

    print("\nAgent tools test passed.")
