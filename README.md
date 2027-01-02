<div align="center">

# Docwise

**Ask questions about your team's docs and get answers you can check: every claim cites its source, and when the docs don't say, Docwise says so.**

<p><a href="https://csjony.github.io/docwise/"><img alt="Open the demo" src="https://img.shields.io/badge/Open%20the%20demo-ask%20the%20handbook-33245e?style=for-the-badge"></a></p>

<p><a href="https://github.com/csjony/docwise/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/csjony/docwise/actions/workflows/ci.yml/badge.svg"></a>
<a href="https://github.com/csjony/docwise/actions/workflows/pages.yml"><img alt="Demo site build" src="https://github.com/csjony/docwise/actions/workflows/pages.yml/badge.svg"></a><br>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white">
<img alt="LlamaIndex" src="https://img.shields.io/badge/LlamaIndex-000000?style=flat-square">
<img alt="RAGAS" src="https://img.shields.io/badge/RAGAS-6D28D9?style=flat-square">
<img alt="Langfuse" src="https://img.shields.io/badge/Langfuse-0A0A0A?style=flat-square">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white">
<img alt="Cloud Run" src="https://img.shields.io/badge/Cloud%20Run-4285F4?style=flat-square&logo=googlecloud&logoColor=white">
<img alt="license MIT" src="https://img.shields.io/badge/license%20MIT-64748b?style=flat-square"></p>

</div>

> Portfolio project, built with AI-assisted engineering. The sample documents describe a made-up company.

![Docwise demo: a question, a short answer, and the handbook page open beside it with the lines it came from highlighted](docs/walkthrough.gif)

The [demo](https://csjony.github.io/docwise/) opens the handbook beside the answer. The listed questions show answers the agent wrote in this repo's build with a small open model, and what it did on the way; any other question gets the closest lines of the handbook, searched in your browser.

A LangGraph workflow rewrites the question, retrieves passages from a LlamaIndex index, grades them, writes a cited answer and checks that answer against the passages before anyone sees it. It ships with an HTTP API, a Streamlit chat screen, Langfuse tracing and Terraform for Cloud Run.

## For reviewers

**What it shows, in 30 seconds**

- An agent built as an explicit graph with retry and give-up paths, not a single prompt.
- An answer's sources are found by code, not claimed by the model: each quote must be in the passage it links to, word for word.
- Retrieval measured on golden questions, with a CI gate; RAGAS and DeepEval suites ready to run with a key.
- Observability with Langfuse traces for every step.
- Google Cloud Run set up with Terraform, tested against a mock provider.

**Code worth reading**

| File | Why |
| --- | --- |
| [`src/docwise/agent.py`](src/docwise/agent.py#L60) | The LangGraph workflow: rewrite, retrieve, grade, answer, check |
| [`src/docwise/conversations.py`](src/docwise/conversations.py) | Conversations in PostgreSQL, or a bounded number in memory |
| [`src/docwise/evals/retrieval.py`](src/docwise/evals/retrieval.py) | Hit rate and MRR on golden questions |
| [`src/docwise/evals/ragas_eval.py`](src/docwise/evals/ragas_eval.py) | RAGAS faithfulness and relevance |
| [`tests/test_agent.py`](tests/test_agent.py) | Tests for every path through the graph |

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
| Answer | The model may use only the graded passages and must cite them as `[n]`. |
| Grounding check | A second call lists each claim with the sentence that supports it. Code then checks that the quoted sentence really is in the passages and that every number in the answer is too, so the model's word alone isn't enough. The passages that hold those sentences become the sources: a marker pointing anywhere else is removed. A quote with words left out doesn't count as it stands: the model is shown the whole sentence and asked again. An ungrounded answer is rewritten once under stricter instructions, then Docwise declines. |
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

Send the returned `conversation_id` with the next question to ask a follow-up. A conversation belongs to the API key it started with; the same id under another key is a new one.

### Where conversations live

Set `DOCWISE_DATABASE_URL` and LangGraph's checkpoints go to PostgreSQL, so a restart loses nothing and any instance can answer the follow-up; `docwise forget --days 30` deletes the ones nobody has continued. Without it, the process remembers the last 1,000 conversations, which is enough for one instance. Either way a conversation keeps its last ten turns.

### Models

`DOCWISE_CHAT_MODEL` takes any LangChain `init_chat_model` string, so the same code runs on several providers:

| Setting | Provider |
|---|---|
| `anthropic:claude-opus-5-5` (default) | Anthropic API |
| `google_vertexai:gemini-2.5-pro` | Vertex AI on GCP (install `langchain-google-vertexai`) |
| `openai:<model>` with `OPENAI_BASE_URL` | OpenAI or any OpenAI-compatible gateway such as OpenRouter or LiteLLM |

Embeddings default to `hash`, a deterministic offline embedding that keeps tests reproducible. It folds everyday word forms together, so "if I lose my laptop" finds "lost or stolen device". Set `DOCWISE_EMBEDDINGS=openai:text-embedding-3-small` (with `llama-index-embeddings-openai`) for production retrieval.

## Quality: three layers of evals

| Layer | Runs | What it checks |
|---|---|---|
| Agent tests | every push | Each branch of the graph with a scripted model: cited answer, wrong source named, search retry, strict re-answer, give-up paths, unparseable replies, follow-ups (on PostgreSQL too), API auth and errors, the Streamlit screen. |
| Retrieval gate | every push | Hit rate and mean reciprocal rank on the golden set ([`evals/golden.jsonl`](evals/golden.jsonl)); the build fails below 0.85 / 0.65. Current: hit rate 1.0, MRR 1.0 with offline embeddings. That is 20 questions over a six-page handbook, so read it as a tripwire for changes, not as a score for your documents. |
| Model-judged | by hand ([LLM evals](.github/workflows/llm-evals.yml)) | RAGAS faithfulness, context recall and context precision; DeepEval faithfulness and answer relevancy per question, and that unanswerable questions are declined. |

The model-judged suite needs API keys and costs money, so it is not part of CI and has not been run in this repository yet.

## Tracing

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and optionally `LANGFUSE_HOST`. Every graph step, prompt, model call and token count is traced, grouped into one Langfuse session per conversation.

## Deploy to Google Cloud Run

[`deploy/gcp/terraform`](deploy/gcp/terraform) creates the Artifact Registry repository, Secret Manager secrets, a runtime service account with access to only those secrets, and two Cloud Run services: `docwise-api` (FastAPI, protected by API keys) and `docwise-ui` (Streamlit, private unless `public_ui = true`). Cloud Run can't start a service before its image and secrets exist, so it takes two applies:

```bash
cd deploy/gcp/terraform
terraform init && terraform apply -var project_id=my-project          # registry, empty secrets, service account
add() { printf '%s' "$2" | gcloud secrets versions add "$1" --data-file=-; }
UI_KEY=$(openssl rand -hex 24)
add docwise-anthropic-api-key "$ANTHROPIC_API_KEY"
add docwise-ui-api-key "$UI_KEY"
add docwise-api-keys "$UI_KEY,$(openssl rand -hex 24)"                # one key for the chat screen, one for you
gcloud builds submit ../../.. --config ../cloudbuild.yaml             # prints the image it pushed
terraform apply -var project_id=my-project -var image=<that image>    # the two services
```

From then on, [`cloudbuild.yaml`](deploy/gcp/cloudbuild.yaml) builds and rolls out both services. The image holds the index, so instances start ready and scale to zero when idle; with other documents or settings a start builds a new index first. Without API keys the container answers no one. There is one API instance until `postgres = true` gives them a shared memory, and then up to `max_instances`, which also caps model spend. CI validates the Terraform and runs `terraform test` against a mock provider; it has not been applied to a real project from this repository.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DOCWISE_CHAT_MODEL` | `anthropic:claude-opus-5-5` | Model for every agent step |
| `DOCWISE_EMBEDDINGS` | `hash` | `hash` or `openai:<model>` |
| `DOCWISE_DOCS_DIR` / `DOCWISE_INDEX_DIR` | `sample_docs` / `.docwise/index` | Where docs are read and the index is stored |
| `DOCWISE_TOP_K` | `5` | Passages retrieved per search |
| `DOCWISE_MAX_ATTEMPTS` | `2` | Searches and answers tried before declining |
| `DOCWISE_API_KEYS` | empty (no auth) | Comma-separated keys for the HTTP API |
| `DOCWISE_REQUIRE_API_KEY` | `false`, `true` in the container | With no keys set, answer no one instead of everyone |
| `DOCWISE_DATABASE_URL` | empty (this process only) | PostgreSQL for conversations |
| `DOCWISE_API_URL` / `DOCWISE_UI_API_KEY` | unset | Lets the Streamlit screen call a deployed API |

Re-running `docwise index` is cheap: it fingerprints the docs and settings and rebuilds only when something changed. An index that no longer matches the documents or settings is refused, not searched.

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
