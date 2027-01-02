FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Exact versions with their hashes, so a build today and one next year install the same code.
COPY requirements.lock ./
RUN pip install --require-hashes -r requirements.lock
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

COPY app ./app
COPY sample_docs ./sample_docs
# Build the index at image build time so a new instance starts ready. With other documents
# (DOCWISE_DOCS_DIR) or settings, the start below builds a new one first.
RUN DOCWISE_INDEX_DIR=/app/.docwise/index docwise index

RUN useradd --uid 10001 --no-create-home docwise && chown -R docwise /app/.docwise
USER docwise
ENV DOCWISE_INDEX_DIR=/app/.docwise/index PORT=8080 \
    DOCWISE_REQUIRE_API_KEY=true
EXPOSE 8080
# Cloud Run sets PORT. The UI service overrides the command (see deploy/gcp).
CMD ["sh", "-c", "docwise index && exec uvicorn docwise.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
