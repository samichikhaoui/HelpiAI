
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


def detect_anomalies(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    contamination: float = 0.1
) -> dict:

    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")

    if columns is None:
        columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

    if not columns:
        raise ValueError("No numerical columns available.")

    for column in columns:

        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Column must be numeric: {column}")

    if {"anomaly_score", "is_anomaly"} & set(df.columns):
        raise ValueError("Reserved output column names already exist.")

    features = df[columns].to_numpy(
        dtype=np.float64,
        na_value=np.nan
    )

    valid_mask = np.isfinite(features).all(axis=1)

    X = features[valid_mask]

    if len(X) < 5:
        raise ValueError(
            "At least 5 valid rows are required."
        )

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=1
    )

    predictions = model.fit_predict(X)

    scores = -model.score_samples(X)

    results = df.loc[valid_mask].copy()

    results["anomaly_score"] = scores
    results["is_anomaly"] = predictions == -1

    results = results.sort_values(
        "anomaly_score",
        ascending=False
    )

    return {
        "features": columns,
        "total_rows": len(df),
        "analyzed_rows": len(results),
        "skipped_rows": len(df) - len(results),
        "anomaly_count": int(results["is_anomaly"].sum()),
        "contamination": contamination,
        "results": results
    }


if __name__ == "__main__":

    df = pd.DataFrame({
        "temperature": [23.0] * 18 + [75.0, 90.0],
        "power_consumption": [120.0] * 18 + [500.0, 650.0]
    })

    result = detect_anomalies(
        df,
        contamination=0.1
    )

    print(f"Features: {result['features']}")
    print(f"Total rows: {result['total_rows']}")
    print(f"Analyzed rows: {result['analyzed_rows']}")
    print(f"Skipped rows: {result['skipped_rows']}")
    print(f"Anomalies detected: {result['anomaly_count']}")

    anomalies = result["results"]

    anomalies = anomalies[anomalies["is_anomaly"]]

    print("\nDetected anomalies:")
    print(anomalies.to_string(index=False))

    assert result["anomaly_count"] == 2

    assert set(anomalies["temperature"]) == {75.0, 90.0}

    print("\nAnomaly detection test passed.")
