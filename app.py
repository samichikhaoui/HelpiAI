
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.express as px

from services.analytics import (
    load_dataset,
    summarize_dataset,
    clean_dataset,
    numeric_statistics
)

from services.api_client import (
    APIError,
    check_health,
    get_datasets,
    get_dataset,
    upload_dataset,
    delete_dataset,
    send_message
)

st.set_page_config(
    page_title="HelpiAI",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("HelpiAI")

page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Assistant", "Documents", "Analytics", "Database"]
)

st.sidebar.divider()

try:
    check_health()
    st.sidebar.success("Backend connected")
except APIError:
    st.sidebar.error("Backend offline")


# Overview
if page == "Overview":

    st.title("Overview")
    st.caption("Data and knowledge workspace")

    try:
        dataset_count = len(get_datasets())
    except APIError:
        dataset_count = "Unavailable"

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", 0)
    col2.metric("Datasets", dataset_count)
    col3.metric("Queries", 0)

    st.divider()
    st.subheader("Recent activity")

    if "dataset_name" in st.session_state:
        st.write(
            f"Dataset loaded: {st.session_state.dataset_name}"
        )
    else:
        st.info("No recent activity.")

# Assistant
elif page == "Assistant":

    st.title("Assistant")
    st.caption("Your data and knowledge assistant.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        datasets = get_datasets()

    except APIError as exc:
        st.error(str(exc))
        st.stop()

    dataset_names = [
        dataset["name"] for dataset in datasets
    ]

    selected_dataset = st.selectbox(
        "Dataset context",
        options=[None] + dataset_names,
        format_func=lambda name: (
            "General assistant" if name is None else name
        )
    )

    if st.session_state.get("chat_dataset") != selected_dataset:
        st.session_state.messages = []
        st.session_state.chat_dataset = selected_dataset

    if selected_dataset is not None:
        st.info(f"Active dataset: {selected_dataset}")
        st.caption(
            "Dataset statistics and preview rows are sent to Gemini. "
            "Use non-confidential data only."
        )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask a question...",
        max_chars=4000
    )

    if prompt and prompt.strip():

        history = [
            {
                "role": message["role"],
                "content": message["content"][:4000]
            }
            for message in st.session_state.messages[-6:]
        ]

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Generating response..."):

                    response = send_message(
                        message=prompt,
                        history=history,
                        dataset_name=selected_dataset
                    )

                    answer = response["answer"]

                st.markdown(answer)

                st.session_state.messages.extend([
                    {
                        "role": "user",
                        "content": prompt
                    },
                    {
                        "role": "assistant",
                        "content": answer
                    }
                ])

            except APIError as exc:
                st.error(str(exc))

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
            content = uploaded_file.getvalue()
            df = load_dataset(BytesIO(content))

            st.session_state.dataset = df
            st.session_state.dataset_name = uploaded_file.name
            st.session_state.dataset_content = content

        except (ValueError, UnicodeError, pd.errors.ParserError):
            st.error("Unable to read the CSV file.")

    if "dataset" in st.session_state:

        df = st.session_state.dataset
        summary = summarize_dataset(df)

        st.subheader(st.session_state.dataset_name)

        if st.button("Save to database"):

            try:
                upload_dataset(
                    st.session_state.dataset_name,
                    st.session_state.dataset_content
                )

                st.success("Dataset saved successfully.")

            except APIError as exc:
                st.error(str(exc))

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
    st.caption("Browse and manage your saved datasets.")

    if "database_message" in st.session_state:
        st.success(
            st.session_state.pop("database_message")
        )

    try:
        datasets = get_datasets()

        if not datasets:
            st.info("No datasets saved yet.")

        else:
            st.metric("Saved datasets", len(datasets))

            st.dataframe(pd.DataFrame(datasets))

            selected_dataset = st.selectbox(
                "Select a dataset",
                [dataset["name"] for dataset in datasets]
            )

            data = get_dataset(selected_dataset)

            st.subheader("Dataset preview")

            st.dataframe(
                pd.DataFrame(
                    data["rows"],
                    columns=data["columns"]
                )
            )

            st.caption("Showing up to 100 rows.")

            st.divider()
            st.subheader("Delete dataset")

            confirm = st.checkbox(
                "I confirm that I want to delete this dataset.",
                key=f"delete_{selected_dataset}"
            )

            if st.button("Delete dataset", disabled=not confirm):

                delete_dataset(selected_dataset)

                st.session_state.database_message = "Dataset deleted."

                st.rerun()

    except APIError as exc:
        st.error(str(exc))
