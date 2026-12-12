FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

# Shell form so $PORT expands at runtime (CONTRACT.md 3.2).
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
