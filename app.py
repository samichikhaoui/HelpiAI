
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
    send_message,
    get_documents,
    upload_document,
    ask_document,
    run_agent,
    run_anomaly_detection
)


st.set_page_config(
    page_title="HelpiAI",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("HelpiAI")

page = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "Assistant",
        "Data Agent",
        "Documents",
        "Analytics",
        "Machine Learning",
        "Database"
    ]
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

    try:
        document_count = len(get_documents())
    except APIError:
        document_count = "Unavailable"

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", document_count)
    col2.metric("Datasets", dataset_count)
    col3.metric(
        "Queries",
        st.session_state.get("query_count", 0)
    )

    st.divider()
    st.subheader("Recent activity")

    activities = {
        "dataset_name": "Dataset loaded",
        "last_document": "Document indexed",
        "last_agent_dataset": "Agent executed",
        "last_ml_dataset": "Anomaly detection completed"
    }

    for key, label in activities.items():

        if key in st.session_state:
            st.write(f"{label}: {st.session_state[key]}")

    if not any(key in st.session_state for key in activities):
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

                st.session_state.query_count = (
                    st.session_state.get("query_count", 0) + 1
                )

            except APIError as exc:
                st.error(str(exc))


# Data Agent
elif page == "Data Agent":

    st.title("Data Agent")
    st.caption(
        "Analyze datasets using AI-selected Python tools."
    )

    st.caption(
        "The agent uses read-only tools. Dataset metadata "
        "and tool results are sent to Gemini. "
        "Use non-confidential data only."
    )

    try:
        datasets = get_datasets()
    except APIError as exc:
        st.error(str(exc))
        st.stop()

    if not datasets:

        st.info(
            "No datasets available. "
            "Import and save a CSV file from Analytics first."
        )

    else:

        selected_dataset = st.selectbox(
            "Select a dataset",
            [dataset["name"] for dataset in datasets],
            key="agent_dataset_selector"
        )

        if (
            st.session_state.get("active_agent_dataset")
            != selected_dataset
        ):
            st.session_state.pop("agent_result", None)
            st.session_state.active_agent_dataset = (
                selected_dataset
            )

        with st.expander("Available tools"):

            st.markdown(
                "**Category counts** — Count occurrences "
                "of values in a column."
            )

            st.markdown(
                "**Filtered mean** — Calculate the average "
                "of a numerical column after filtering rows."
            )

            st.caption(
                "Calculations use the original dataset, "
                "including duplicate rows."
            )

        with st.form("agent_question_form"):

            question = st.text_area(
                "Question",
                placeholder="Ask a question about this dataset...",
                max_chars=4000
            )

            submitted = st.form_submit_button("Run agent")

        if submitted:

            st.session_state.pop("agent_result", None)

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                try:
                    with st.spinner("Running data agent..."):

                        result = run_agent(
                            question=question,
                            dataset_name=selected_dataset
                        )

                    st.session_state.agent_result = {
                        "question": question,
                        "answer": result["answer"],
                        "tool_calls": result["tool_calls"]
                    }

                    st.session_state.last_agent_dataset = (
                        selected_dataset
                    )

                    st.session_state.query_count = (
                        st.session_state.get("query_count", 0) + 1
                    )

                except APIError as exc:
                    st.error(str(exc))

        if "agent_result" in st.session_state:

            result = st.session_state.agent_result

            st.divider()

            with st.chat_message("user"):
                st.markdown(result["question"])

            with st.chat_message("assistant"):
                st.markdown(result["answer"])

            st.subheader("Executed tools")

            tool_calls = result["tool_calls"]

            st.metric("Tool calls", len(tool_calls))

            if not tool_calls:
                st.info("No tools were executed.")

            for index, call in enumerate(tool_calls, start=1):

                with st.expander(
                    f"Tool {index} — {call['name']}",
                    expanded=True
                ):

                    arguments, output = st.columns(2)

                    with arguments:
                        st.markdown("**Arguments**")
                        st.json(call["arguments"])

                    with output:
                        st.markdown("**Result**")
                        st.json(call["result"])

                    if "error" in call["result"]:

                        st.warning("Tool execution failed.")

                    elif "counts" in call["result"]:

                        counts = pd.DataFrame(
                            call["result"]["counts"]
                        )

                        if not counts.empty:

                            counts["value"] = (
                                counts["value"].fillna("(Missing)")
                            )

                            fig = px.bar(
                                counts,
                                x="value",
                                y="count",
                                title="Category distribution",
                                labels={
                                    "value": "Category",
                                    "count": "Count"
                                }
                            )

                            st.plotly_chart(
                                fig,
                                key=f"agent_chart_{index}"
                            )

                    elif "mean" in call["result"]:

                        mean = call["result"]["mean"]

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Calculated mean",
                            f"{mean:.2f}"
                            if mean is not None
                            else "Unavailable"
                        )

                        col2.metric(
                            "Matching rows",
                            call["result"]["matching_rows"]
                        )


# Documents
elif page == "Documents":

    st.title("Documents")
    st.caption("Upload, index and explore your documents.")

    st.subheader("Import document")

    st.caption(
        "PDF text is sent to Gemini for embedding generation "
        "and document question answering. "
        "Use non-confidential documents only."
    )

    uploaded_pdf = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"]
    )

    st.caption(
        "Maximum file size: 10 MB. "
        "Maximum indexed chunks: 30 per document. "
        "Uploading an existing filename replaces its index."
    )

    if st.button(
        "Index document",
        disabled=uploaded_pdf is None
    ):

        try:
            with st.spinner("Indexing document..."):

                result = upload_document(
                    uploaded_pdf.name,
                    uploaded_pdf.getvalue()
                )

            st.success(
                f"Document indexed successfully: "
                f"{result['pages']} pages, "
                f"{result['chunks']} chunks."
            )

            st.session_state.last_document = (
                result["document_name"]
            )

            st.session_state.pop("document_result", None)

        except APIError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Indexed documents")

    try:
        documents = get_documents()
    except APIError as exc:
        st.error(str(exc))
        st.stop()

    if not documents:

        st.info("No documents indexed yet.")

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Documents", len(documents))

        col2.metric(
            "Pages",
            sum(doc["pages"] for doc in documents)
        )

        col3.metric(
            "Chunks",
            sum(doc["chunks"] for doc in documents)
        )

        st.dataframe(pd.DataFrame(documents))

        st.divider()
        st.subheader("Ask your document")

        selected_document = st.selectbox(
            "Select a document",
            [
                doc["document_name"]
                for doc in documents
            ]
        )

        if (
            st.session_state.get("active_document")
            != selected_document
        ):
            st.session_state.pop("document_result", None)
            st.session_state.active_document = selected_document

        with st.form("document_question_form"):

            question = st.text_area(
                "Question",
                placeholder="Ask a question about this document...",
                max_chars=4000
            )

            top_k = st.slider(
                "Number of passages to retrieve",
                min_value=1,
                max_value=5,
                value=3
            )

            submitted = st.form_submit_button("Ask document")

        if submitted:

            st.session_state.pop("document_result", None)

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                try:
                    with st.spinner(
                        "Searching document and generating answer..."
                    ):

                        result = ask_document(
                            question=question,
                            document_name=selected_document,
                            top_k=top_k
                        )

                    st.session_state.document_result = {
                        "question": question,
                        "answer": result["answer"],
                        "sources": result["sources"]
                    }

                    st.session_state.query_count = (
                        st.session_state.get("query_count", 0) + 1
                    )

                except APIError as exc:
                    st.error(str(exc))

        if "document_result" in st.session_state:

            result = st.session_state.document_result

            st.divider()

            with st.chat_message("user"):
                st.markdown(result["question"])

            with st.chat_message("assistant"):
                st.markdown(result["answer"])

            st.subheader("Retrieved sources")

            if not result["sources"]:
                st.info("No sources retrieved.")

            for source in result["sources"]:

                with st.expander(
                    f"{source['document_name']} | "
                    f"Page {source['page']} | "
                    f"Chunk {source['chunk_id']}"
                ):

                    st.caption(
                        f"Cosine similarity: "
                        f"{source['score']:.4f}"
                    )

                    st.text(source["text"])

            st.caption(
                "Retrieved passages are ranked by similarity. "
                "Scores are not confidence probabilities."
            )


# Analytics
elif page == "Analytics":

    st.title("Data Analytics")
    st.caption("Import, explore and clean your datasets.")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if st.button(
        "Load dataset",
        disabled=uploaded_file is None
    ):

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


# Machine Learning
elif page == "Machine Learning":

    st.title("Machine Learning")

    st.caption(
        "Unsupervised anomaly detection using Isolation Forest."
    )

    st.info(
        "All calculations run locally. "
        "No data is sent to Gemini."
    )

    try:
        datasets = get_datasets()

    except APIError as exc:
        st.error(str(exc))
        st.stop()

    if not datasets:

        st.info(
            "No datasets available. "
            "Import and save a CSV file from Analytics first."
        )

        st.stop()

    selected_dataset = st.selectbox(
        "Select a dataset",
        [dataset["name"] for dataset in datasets],
        key="ml_dataset_selector"
    )

    if (
        st.session_state.get("active_ml_dataset")
        != selected_dataset
    ):
        st.session_state.pop("ml_result", None)
        st.session_state.active_ml_dataset = selected_dataset

    try:
        data = get_dataset(selected_dataset)

        preview_df = pd.DataFrame(
            data["rows"],
            columns=data["columns"]
        )

    except APIError as exc:
        st.error(str(exc))
        st.stop()

    numeric_columns = preview_df.select_dtypes(
        include="number"
    ).columns.tolist()

    st.subheader("Model configuration")

    with st.expander("About Isolation Forest"):

        st.write(
            "Isolation Forest detects unusual observations "
            "by isolating them through random tree splits. "
            "It does not require labeled training data."
        )

        st.caption(
            "Higher anomaly scores indicate more unusual "
            "observations, not probabilities."
        )

    with st.form("anomaly_detection_form"):

        st.text_input(
            "Algorithm",
            value="Isolation Forest",
            disabled=True
        )

        selected_columns = st.multiselect(
            "Numerical features",
            options=data["columns"],
            default=numeric_columns,
            key=f"ml_features_{selected_dataset}"
        )

        st.caption(
            "Suggested features are inferred from the dataset "
            "preview. Select numerical columns only. "
            "The backend validates the full dataset."
        )

        contamination = st.slider(
            "Expected anomaly proportion",
            min_value=0.01,
            max_value=0.50,
            value=0.10,
            step=0.01,
            format="%.2f"
        )

        st.caption(
            "A value of 0.10 represents an expected "
            "anomaly proportion of 10%."
        )

        submitted = st.form_submit_button(
            "Run anomaly detection"
        )

    if submitted:

        st.session_state.pop("ml_result", None)

        if not selected_columns:

            st.warning(
                "Select at least one numerical feature."
            )

        else:

            try:
                with st.spinner("Training Isolation Forest..."):

                    result = run_anomaly_detection(
                        dataset_name=selected_dataset,
                        columns=selected_columns,
                        contamination=contamination
                    )

                st.session_state.ml_result = result

                st.session_state.last_ml_dataset = (
                    selected_dataset
                )

            except APIError as exc:
                st.error(str(exc))

    if "ml_result" in st.session_state:

        result = st.session_state.ml_result

        results_df = pd.DataFrame(result["results"])

        anomalies = results_df[
            results_df["is_anomaly"]
        ]

        st.divider()
        st.subheader("Detection results")

        st.caption(
            f"Dataset: {result['dataset_name']} | "
            f"Contamination: {result['contamination']:.0%}"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total rows",
            result["total_rows"]
        )

        col2.metric(
            "Analyzed rows",
            result["analyzed_rows"]
        )

        col3.metric(
            "Skipped rows",
            result["skipped_rows"]
        )

        col4.metric(
            "Detected anomalies",
            result["anomaly_count"]
        )

        anomaly_rate = (
            result["anomaly_count"]
            / result["analyzed_rows"]
        )

        st.write(
            f"Detected anomaly rate: {anomaly_rate:.1%}"
        )

        st.caption(
            "Rows with missing or infinite feature values "
            "are excluded. Duplicate rows are retained. "
            "The original dataset is not modified."
        )

        st.divider()
        st.subheader("Anomaly visualization")

        features = result["features"]

        col1, col2 = st.columns(2)

        with col1:

            x_column = st.selectbox(
                "X-axis",
                features,
                key="ml_x_axis"
            )

        with col2:

            y_options = features + ["anomaly_score"]

            y_column = st.selectbox(
                "Y-axis",
                y_options,
                index=len(features) - 1
                if len(features) > 1
                else len(features),
                key="ml_y_axis"
            )

        plot_df = pd.DataFrame({
            "x": results_df[x_column],
            "y": results_df[y_column],
            "classification": results_df["is_anomaly"].map({
                True: "Anomaly",
                False: "Normal"
            }),
            "score": results_df["anomaly_score"]
        })

        fig = px.scatter(
            plot_df,
            x="x",
            y="y",
            color="classification",
            color_discrete_map={
                "Normal": "#79C4F5",
                "Anomaly": "#FF6464"
            },
            hover_data=["score"],
            labels={
                "x": x_column,
                "y": y_column,
                "classification": "Classification",
                "score": "Anomaly score"
            },
            title="Anomaly distribution"
        )

        fig.update_traces(
            marker=dict(size=11, opacity=0.8)
        )

        st.plotly_chart(fig, key="ml_scatter")

        st.subheader("Anomaly score ranking")

        ranking_df = pd.DataFrame({
            "rank": range(1, len(results_df) + 1),
            "score": results_df["anomaly_score"].to_numpy(),
            "classification": plot_df[
                "classification"
            ].to_numpy()
        })

        fig = px.bar(
            ranking_df.head(100),
            x="rank",
            y="score",
            color="classification",
            color_discrete_map={
                "Normal": "#79C4F5",
                "Anomaly": "#FF6464"
            },
            labels={
                "rank": "Observation rank",
                "score": "Anomaly score",
                "classification": "Classification"
            }
        )

        st.plotly_chart(fig, key="ml_ranking")

        st.caption(
            "Showing up to 100 observations ranked "
            "by anomaly score."
        )

        st.divider()

        anomalies_tab, all_results_tab = st.tabs([
            "Detected anomalies",
            "All analyzed rows"
        ])

        with anomalies_tab:

            if anomalies.empty:
                st.success("No anomalies detected.")

            else:
                st.dataframe(anomalies)

        with all_results_tab:
            st.dataframe(results_df)

        st.download_button(
            "Download anomaly detection results",
            data=results_df.to_csv(index=False),
            file_name="anomaly_results.csv",
            mime="text/csv"
        )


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

            if st.button(
                "Delete dataset",
                disabled=not confirm
            ):

                delete_dataset(selected_dataset)

                st.session_state.database_message = (
                    "Dataset deleted."
                )

                st.session_state.pop("agent_result", None)
                st.session_state.pop("ml_result", None)

                st.rerun()

    except APIError as exc:
        st.error(str(exc))
