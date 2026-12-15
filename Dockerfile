
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY api.py app.py ./
COPY services/ ./services/
COPY database/ ./database/
COPY assets/ ./assets/

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
