FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.lock.txt .
RUN pip install --no-cache-dir -r requirements.lock.txt

# Download the search models into the image so that the first question doesn't wait for them.
COPY search_models.py .
RUN python search_models.py

COPY . .
RUN useradd --create-home --uid 10001 appuser && mkdir -p chroma_db && chown -R appuser:appuser /app
USER appuser

VOLUME ["/app/chroma_db"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
