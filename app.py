
import streamlit as st
import pandas as pd
import plotly.express as px

from services.analytics import (
    load_dataset,
    summarize_dataset,
    clean_dataset,
    numeric_statistics
)

from database.storage import (
    init_database,
    save_dataset,
    get_datasets,
    read_dataset
)


st.set_page_config(
    page_title="HelpiAI",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_database()


st.sidebar.title("HelpiAI")

page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Assistant", "Documents", "Analytics", "Database"]
)


# Overview
if page == "Overview":

    st.title("Overview")
    st.caption("Data and knowledge workspace")

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", 0)
    col2.metric("Datasets", len(get_datasets()))
    col3.metric("Queries", 0)

    st.divider()

    st.subheader("Recent activity")

    if "dataset_name" in st.session_state:
        st.write(f"Dataset loaded: {st.session_state.dataset_name}")
    else:
        st.info("No recent activity.")


# Assistant
elif page == "Assistant":

    st.title("Assistant")


# Documents
elif page == "Documents":

    st.title("Documents")


# Analytics
elif page == "Analytics":

    st.title("Data Analytics")
    st.caption("Import, explore and clean your datasets.")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if st.button("Load dataset", disabled=uploaded_file is None):

        try:
            df = load_dataset(uploaded_file)

            st.session_state.dataset = df
            st.session_state.dataset_name = uploaded_file.name

        except (ValueError, UnicodeError, pd.errors.ParserError):
            st.error("Unable to read the CSV file.")

    if "dataset" in st.session_state:

        df = st.session_state.dataset

        summary = summarize_dataset(df)

        st.subheader(st.session_state.dataset_name)

        if st.button("Save to database"):
            save_dataset(df, st.session_state.dataset_name)
            st.success("Dataset saved successfully.")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", summary["rows"])
        col2.metric("Columns", summary["columns"])
        col3.metric("Missing values", summary["missing_values"])
        col4.metric("Duplicates", summary["duplicates"])

        st.divider()

        preview, statistics, cleaning, visualization = st.tabs(
            ["Preview", "Statistics", "Data Cleaning", "Visualization"]
        )

        with preview:

            st.dataframe(df.head(100))

        with statistics:

            if len(df.select_dtypes(include="number").columns) > 0:
                st.dataframe(numeric_statistics(df))
            else:
                st.info("No numerical columns found.")

        with cleaning:

            st.subheader("Clean dataset")

            remove_missing = st.checkbox(
                "Remove rows with missing values"
            )

            cleaned_df = clean_dataset(df, remove_missing)

            st.write(f"Original rows: {len(df)}")
            st.write(f"Cleaned rows: {len(cleaned_df)}")

            st.dataframe(cleaned_df.head(100))

            st.download_button(
                "Download cleaned dataset",
                cleaned_df.to_csv(index=False),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        with visualization:

            numeric_columns = df.select_dtypes(
                include="number"
            ).columns.tolist()

            if numeric_columns:

                column = st.selectbox(
                    "Select a numerical column",
                    numeric_columns
                )

                fig = px.histogram(
                    df,
                    x=column,
                    title=f"Distribution of {column}",
                    template="plotly_white"
                )

                st.plotly_chart(fig)

            else:
                st.info("No numerical columns available.")


# Database
elif page == "Database":

    st.title("Database")
    st.caption("Browse your saved datasets.")

    datasets = get_datasets()

    if datasets.empty:

        st.info("No datasets saved yet.")

    else:

        st.metric("Saved datasets", len(datasets))

        st.dataframe(datasets)

        selected_dataset = st.selectbox(
            "Select a dataset",
            datasets["name"].tolist()
        )

        st.subheader("Dataset preview")

        df = read_dataset(selected_dataset)

        st.dataframe(df)
