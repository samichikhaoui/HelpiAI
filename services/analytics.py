
import pandas as pd


def load_dataset(file):
    return pd.read_csv(file)


def summarize_dataset(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }


def clean_dataset(df, remove_missing=False):
    df = df.drop_duplicates()

    if remove_missing:
        df = df.dropna()

    return df.reset_index(drop=True)


def numeric_statistics(df):
    return df.select_dtypes(include="number").describe()
