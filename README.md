# HelpiAI

[![CI](https://github.com/samichikhaoui/HelpiAI/actions/workflows/ci.yml/badge.svg)](https://github.com/samichikhaoui/HelpiAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**Data & Knowledge Workspace**

HelpiAI is a Python application for exploring structured data, asking questions about PDF documents and running machine learning workflows from a single interface. It combines conventional data processing with an LLM-powered assistant, retrieval-augmented generation (RAG) and a read-only data agent.

The project explores how to build a modular AI application in which the frontend, API, model integration and persistence layer are separated, and numerical calculations remain in Python rather than being delegated to an LLM.

## Features

| Module | Description |
| --- | --- |
| Overview | Dataset and document counts, session query count and recent activity. |
| Assistant | Gemini-powered conversation with recent chat history and optional dataset statistics and preview context. |
| Data Agent | Function calling for category counts and filtered numerical means, with visible tool arguments and results. |
| Documents | PDF text extraction, chunking, embeddings, semantic retrieval and answers with retrieved source passages and page numbers. |
| Analytics | CSV import, summary statistics, missing value and duplicate detection, cleaning, interactive histograms and CSV export. |
| Machine Learning | Unsupervised anomaly detection with Isolation Forest, configurable features and contamination, ranked scores, interactive plots and CSV export. |
| Database | Persistent SQLite dataset storage, preview, listing and deletion. |

## Screenshots

### Machine learning — anomaly detection

![Isolation Forest anomaly distribution](docs/screenshots/anomaly-distribution.png)

![Ranked anomaly scores](docs/screenshots/anomaly-ranking.png)

### Data agent — function calling

The agent calculates a filtered mean using a Python tool and displays the executed tool's arguments and result.

![Data agent filtered mean](docs/screenshots/data-agent.png)

### Document question answering — RAG

![Document answer with retrieved source](docs/screenshots/document-rag.png)

## Architecture

```mermaid
flowchart TD
    U[User / Browser] --> UI[Streamlit frontend]
    UI -->|HTTPX / REST / JSON| API[FastAPI backend]
    UI --> A[Pandas analytics and Plotly]
    API --> S[Dataset storage]
    API --> C[Assistant and dataset context]
    API --> R[PDF indexing and RAG]
    API --> T[Read-only data agent]
    API --> M[Isolation Forest]
    S --> DB[(SQLite)]
    R --> V[Embeddings and cosine retrieval]
    V --> DB
    C --> S
    T --> S
    M --> S
    C <-->|Text generation| G[Gemini API]
    R <-->|Text generation| G
    V <-->|Embeddings| G
    T <-->|Function calling| G
```

The Streamlit frontend communicates with FastAPI through an HTTPX client. CSV preview and cleaning also run directly in the frontend. The backend handles persistence, LLM integration, document retrieval, agent tool execution and anomaly detection.

With Docker Compose, the frontend and backend run in separate containers using the same application image. The backend uses a named volume for persistent SQLite storage. Gemini is an external service; the data analysis and anomaly detection pipelines do not require it.

### Document retrieval pipeline

1. Extract text from PDF pages using pypdf.
2. Split the extracted text into overlapping chunks (800 characters, 150-character overlap).
3. Generate 768-dimensional embeddings using Gemini.
4. Store chunk text, page metadata and embedding vectors in SQLite.
5. Embed the user's question and rank relevant chunks using cosine similarity.
6. Pass the retrieved passages to Gemini and return an answer together with source metadata.

### Data agent

Gemini selects from a predefined set of read-only Python tools:

- `get_category_counts`: count occurrences of categorical values.
- `calculate_filtered_mean`: calculate a numerical mean after an exact-value filter.

The backend validates tool arguments, restricts operations to the selected dataset and limits tool execution rounds. Tool results are returned to Gemini to produce the final answer. The UI displays the calls and their results. The agent does not execute arbitrary Python or modify datasets.

### Machine learning

Isolation Forest is fitted on selected numerical columns using scikit-learn. Rows with missing or non-finite feature values are excluded; duplicate rows are retained. The original dataset is not modified. The contamination parameter controls the outlier threshold, and larger anomaly scores indicate more unusual observations, not probabilities.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language | Python 3.12 |
| Frontend | Streamlit, Plotly |
| Backend | FastAPI, Uvicorn, Pydantic, HTTPX |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn (Isolation Forest) |
| Generative AI | Google Gemini SDK, function calling, embeddings |
| Document processing | pypdf, cosine similarity |
| Storage | SQLite, NumPy float32 embedding vectors |
| Testing | Pytest, FastAPI TestClient, monkeypatch |
| Infrastructure | Docker, Docker Compose, GitHub Actions |

## Project structure

```text
HelpiAI/
├── .github/workflows/ci.yml
├── assets/
│   ├── rag_demo.pdf
│   └── sensor_data.csv
├── database/
│   ├── storage.py
│   └── vector_store.py
├── services/
│   ├── agent.py
│   ├── agent_tools.py
│   ├── analytics.py
│   ├── anomaly_detection.py
│   ├── api_client.py
│   ├── dataset_context.py
│   ├── documents.py
│   ├── embeddings.py
│   ├── indexing.py
│   ├── llm.py
│   ├── prompts.py
│   ├── rag.py
│   └── retrieval.py
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   └── test_services.py
├── docs/screenshots/
├── api.py
├── app.py
├── compose.yaml
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── README.md
```

## Getting started

### Prerequisites

- Python 3.12 (tested locally with Python 3.12.10), or Docker with Docker Compose.
- A Gemini API key for the Assistant, Data Agent and document indexing/question answering. See [Google AI Studio](https://aistudio.google.com/) to obtain a key. Availability and usage limits depend on the selected model and API plan.

CSV analytics, SQLite and anomaly detection do not require Gemini calls.

Clone or download this repository and run the following commands from its root directory.

### Option 1 — Docker Compose

Start Docker Desktop (or a compatible Docker Engine) and create your local environment file from the provided template:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS, use `cp .env.example .env`. If `.env` already exists, keep it and edit it instead of overwriting it. Set the Gemini API key and model configuration using the variables in `.env.example`.

```sh
docker compose up --build -d
docker compose ps
```

Open [HelpiAI](http://localhost:8501) or [Swagger UI](http://localhost:8000/docs).

Useful commands:

```sh
docker compose logs -f
docker compose down
docker compose up -d
```

The named volume `helpiai_data` retains the SQLite database across container recreation. The Docker database is separate from the local Python installation's database and starts empty. Do not use `docker compose down -v` unless you intend to delete the Docker data.

### Option 2 — Local Python setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On Linux or macOS, activate the environment with `source .venv/bin/activate` and use `cp` instead of `Copy-Item`. Keep an existing `.env` file rather than overwriting it. Configure the Gemini key and model in `.env` using `.env.example`.

Start the backend in one terminal:

```sh
python -m uvicorn api:app --reload
```

Start the frontend in a second terminal with the same virtual environment activated:

```sh
python -m streamlit run app.py
```

Open the URLs listed above. Stop any Docker containers using ports 8000 and 8501 before starting the local servers.

### Configuration

| Setting | Purpose |
| --- | --- |
| Gemini settings in `.env.example` | API credentials and model selection. |
| `HELPIAI_API_URL` | Backend URL; defaults to `http://127.0.0.1:8000` locally. |
| `HELPIAI_DB_PATH` | SQLite path; defaults to `database/helpiai.db` locally. |

Docker Compose sets the backend URL to `http://backend:8000` and the database path to `/app/data/helpiai.db`. The `.env` file is passed to the backend at runtime rather than copied into the image.

## Try the included examples

1. In **Analytics**, upload `assets/sensor_data.csv`, load it and save it to the database.
2. In **Assistant**, select the dataset and ask how many rows it contains.
3. In **Data Agent**, ask: "What is the average temperature of sensors with a warning status?" The expected filtered mean is 44.2 over two matching rows.
4. In **Documents**, index `assets/rag_demo.pdf` and ask: "How can I store data locally?" Inspect the retrieved passage from page 2 about SQLite.
5. In **Machine Learning**, select `sensor_data.csv`, use `temperature`, `humidity` and `power_consumption`, set contamination to 0.10 and run detection.

Observed machine learning result on the included demonstration dataset, reproduced locally and in Docker:

| Metric | Result |
| --- | ---: |
| Total rows | 10 |
| Analyzed rows | 9 |
| Skipped rows | 1 |
| Detected anomalies | 1 |
| Flagged device | D005 |
| Anomaly score | 0.6561 |

The sample is a functional demonstration, not a benchmark of model accuracy or generalization.

## REST API

Interactive API documentation: [Swagger UI](http://localhost:8000/docs).

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Backend health check |
| GET | `/datasets` | List datasets |
| POST | `/datasets` | Upload and save CSV (multipart file) |
| GET | `/datasets/{name}` | Dataset preview |
| DELETE | `/datasets/{name}` | Delete a dataset |
| POST | `/chat` | Assistant chat with optional dataset context |
| GET | `/documents` | List indexed documents |
| POST | `/documents` | Upload and index PDF (multipart file) |
| POST | `/documents/ask` | Ask a question about an indexed PDF |
| POST | `/agent/run` | Run the data agent |
| POST | `/anomalies/run` | Run anomaly detection |

Example request to `POST /anomalies/run` in Swagger, after saving `sensor_data.csv`:

```json
{
  "dataset_name": "sensor_data.csv",
  "columns": ["temperature", "humidity", "power_consumption"],
  "contamination": 0.1
}
```

## Testing and continuous integration

Install development dependencies and execute the test suite:

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -v
```

The test suite contains 30 tests:

| Test category | Tests |
| --- | ---: |
| Service unit tests | 9 |
| Database integration tests | 7 |
| FastAPI integration tests | 14 |
| Total | 30 |

Tests use temporary SQLite databases, simulated Gemini responses and deterministic test embeddings. They cover data cleaning, retrieval ranking, agent tools, database operations, API validation and anomaly detection without live Gemini calls. The complete suite passed locally on Windows; Docker startup, CSV persistence across container recreation and anomaly detection were also tested manually.

The CI workflow in `.github/workflows/ci.yml` automatically runs dependency checks and the test suite on Ubuntu with Python 3.12 on pushes and pull requests. The first GitHub Actions run completed successfully in 43 seconds, validating the test suite in a clean Linux environment.

## Security and privacy

- Keep API keys in `.env`; do not commit that file or private documents.
- The Docker build excludes local databases, secrets and private assets. The Compose ports are bound to localhost.
- Analytics and anomaly detection execute locally, but Gemini-powered features send relevant prompts, dataset context, tool results or document text to the external API. Use non-confidential demonstration data unless the applicable data-handling requirements are satisfied.
- The agent only exposes predefined read-only tools. These controls are not a comprehensive security sandbox or an authentication system.

## Limitations and future work

- This is a local portfolio application, not an authenticated multi-user production service.
- CSV and PDF uploads are limited to 10 MB per file; indexing is capped at 30 chunks per document. Scanned PDFs without extractable text are not supported.
- Semantic retrieval uses cosine similarity over SQLite-stored embeddings and is intended for small document collections. LLM answers can be incomplete or incorrect; retrieved sources should be checked.
- The agent supports a limited tool set. Chat history and query counters are session-based, not persistent across restarts.
- Isolation Forest is an exploratory unsupervised method. The expected contamination is not a measured anomaly rate or a guarantee of correct classification.
- Potential extensions include authentication, persistent chat history, more agent tools, scalable vector search, additional ML models and evaluation on larger labeled datasets.


## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.
