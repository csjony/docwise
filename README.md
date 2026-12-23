# Docwise

**Ask questions about your team's docs and get answers you can check: every claim cites its source, and when the docs don't say, Docwise says so.**

Docwise is a retrieval-augmented question-answering agent for internal handbooks, runbooks and policies. A LangGraph workflow rewrites the question, retrieves passages from a LlamaIndex index, grades them, writes a cited answer and then checks that answer against the passages before anyone sees it. It ships with an HTTP API, a Streamlit chat screen, Langfuse tracing, an offline retrieval quality gate in CI, RAGAS and DeepEval suites, and Terraform for Google Cloud Run.

> Portfolio project by Md. Jamshedul Hoque, built with AI-assisted engineering. The sample documents describe a made-up company.

[![CI](https://github.com/csjony/docwise/actions/workflows/ci.yml/badge.svg)](https://github.com/csjony/docwise/actions/workflows/ci.yml)

**[Search the handbook in your browser](https://csjony.github.io/docwise/)**: CI indexes the sample handbook and publishes the index with the page, which embeds your question with a JavaScript copy of the offline embedder and ranks the same chunk vectors LlamaIndex stored. You see the passages the agent may cite, with the words that matched, and the exact grading and answer prompts the agent would send with them. The retrieval quality gate runs live on the page too (hit rate, mean reciprocal rank and the rank of the right document for every golden question), and the page checks on load that its search returns the same passages and scores as the Python retriever. Writing the answer needs a model key, so the page stops at the prompts.

| Search with highlighted matches | The quality gate |
|---|---|
| [![Retrieved passages for a question](https://csjony.github.io/docwise/shots/search.png)](https://csjony.github.io/docwise/) | [![Hit rate, MRR and the golden questions](https://csjony.github.io/docwise/shots/gate.png)](https://csjony.github.io/docwise/#gate) |

## How an answer is made

```mermaid
flowchart LR
    Q([question]) --> RW[rewrite query<br/>uses chat history]
    RW --> RT[retrieve top-k<br/>LlamaIndex]
    RT --> GR{grade passages}
    GR -- none relevant, attempts left --> RW
    GR -- none relevant, no attempts --> NF([not found])
    GR -- relevant --> AN[answer with<br/>citations]
    AN --> CK{grounded?}
    CK -- yes --> OK([answer + sources])
    CK -- no, attempts left --> AN
    CK -- no, no attempts --> NF
```

| Step | Why it is there |
|---|---|
| Rewrite | Follow-ups like "can I carry them over?" become a standalone search using the last turns (LangGraph checkpointer per conversation). A failed search is retried with different words. |
| Grade | Passages that only share words with the question are dropped before the model writes anything. |
| Answer | The model may use only the graded passages and must cite them as `[n]`. Citations to passages that do not exist are removed. |
| Grounding check | A second call lists unsupported claims. An ungrounded answer is rewritten once under stricter instructions, then Docwise declines. |
| Fail safe | Every step asks for JSON. A reply that does not parse counts as "not relevant" or "not grounded", so an unchecked answer is never shown. |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,ui]"
cp .env.example .env          # add ANTHROPIC_API_KEY (or pick another provider below)
docwise index                 # indexes sample_docs/ into .docwise/index
docwise ask "Can I deploy on a Friday?"
docwise serve                 # HTTP API on :8080
streamlit run app/streamlit_app.py
```

```bash
curl -s localhost:8080/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How many days of annual leave do I get?"}'
# {"conversation_id": "...", "answer": "Full-time staff get 25 days ... [1]", "answered": true,
#  "citations": [{"n": 1, "source": "leave.md", "text": "..."}]}
```

Send the returned `conversation_id` with the next question to ask a follow-up.

### Models

`DOCWISE_CHAT_MODEL` takes any LangChain `init_chat_model` string, so the same code runs on several providers:

| Setting | Provider |
|---|---|
| `anthropic:claude-opus-5-5` (default) | Anthropic API |
| `google_vertexai:gemini-2.5-pro` | Vertex AI on GCP (install `langchain-google-vertexai`) |
| `openai:<model>` with `OPENAI_BASE_URL` | OpenAI or any OpenAI-compatible gateway such as OpenRouter or LiteLLM |

Embeddings default to `hash`, a deterministic offline embedding that keeps tests reproducible. Set `DOCWISE_EMBEDDINGS=openai:text-embedding-3-small` (with `llama-index-embeddings-openai`) for production retrieval.

## Quality: three layers of evals

| Layer | Runs | What it checks |
|---|---|---|
| Agent tests | every push | Each branch of the graph with a scripted model: cited answer, search retry, strict re-answer, give-up paths, unparseable replies, follow-ups, API auth and errors, the Streamlit screen. |
| Retrieval gate | every push | Hit rate and mean reciprocal rank on the golden set ([`evals/golden.jsonl`](evals/golden.jsonl)); the build fails below 0.85 / 0.65. Current: hit rate 1.0, MRR 0.96 with offline embeddings. |
| Model-judged | by hand ([LLM evals](.github/workflows/llm-evals.yml)) | RAGAS faithfulness, context recall and context precision; DeepEval faithfulness and answer relevancy per question, and that unanswerable questions are declined. |

The model-judged suite needs API keys and costs money, so it is not part of CI and has not been run in this repository yet.

## Tracing

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and optionally `LANGFUSE_HOST`. Every graph step, prompt, model call and token count is traced, grouped into one Langfuse session per conversation.

## Deploy to Google Cloud Run

[`deploy/gcp/terraform`](deploy/gcp/terraform) creates the Artifact Registry repository, Secret Manager secrets, a runtime service account with access to only those secrets, and two Cloud Run services: `docwise-api` (FastAPI, protected by API keys) and `docwise-ui` (Streamlit, private unless `public_ui = true`). [`deploy/gcp/cloudbuild.yaml`](deploy/gcp/cloudbuild.yaml) builds the image and rolls out both services.

```bash
cd deploy/gcp/terraform
terraform init && terraform apply -var project_id=my-project
printf '%s' "$ANTHROPIC_API_KEY" | gcloud secrets versions add docwise-anthropic-api-key --data-file=-
gcloud builds submit ../../.. --config ../cloudbuild.yaml
```

The image builds the index at build time, so instances start ready and scale to zero when idle. `max_instances` caps model spend under load. CI validates the Terraform; it has not been applied to a real project from this repository.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DOCWISE_CHAT_MODEL` | `anthropic:claude-opus-5-5` | Model for every agent step |
| `DOCWISE_EMBEDDINGS` | `hash` | `hash` or `openai:<model>` |
| `DOCWISE_DOCS_DIR` / `DOCWISE_INDEX_DIR` | `sample_docs` / `.docwise/index` | Where docs are read and the index is stored |
| `DOCWISE_TOP_K` | `5` | Passages retrieved per search |
| `DOCWISE_MAX_ATTEMPTS` | `2` | Searches and answers tried before declining |
| `DOCWISE_API_KEYS` | empty (no auth) | Comma-separated keys for the HTTP API |
| `DOCWISE_API_URL` / `DOCWISE_UI_API_KEY` | unset | Lets the Streamlit screen call a deployed API |

Re-running `docwise index` is cheap: it fingerprints the docs and settings and rebuilds only when something changed.

## Project layout

```
src/docwise/        agent (LangGraph), index (LlamaIndex), retriever (LangChain), api (FastAPI), cli, evals/
app/                Streamlit chat screen
sample_docs/        made-up team handbook used by the demo and tests
evals/golden.jsonl  questions, reference answers and source files
tests/              offline tests; tests/llm_evals needs real models
deploy/gcp/         Terraform and Cloud Build for Cloud Run
```

## License

MIT
