FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[ui]"

COPY app ./app
COPY sample_docs ./sample_docs
# Build the index at image build time so a new instance starts ready.
# Mount your own docs at /app/docs and set DOCWISE_DOCS_DIR to index those instead.
RUN DOCWISE_INDEX_DIR=/app/.docwise/index docwise index

RUN useradd --uid 10001 --no-create-home docwise && chown -R docwise /app/.docwise
USER docwise
ENV DOCWISE_INDEX_DIR=/app/.docwise/index PORT=8080
EXPOSE 8080
# Cloud Run sets PORT. The UI service overrides the command (see deploy/gcp).
CMD ["sh", "-c", "uvicorn docwise.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
