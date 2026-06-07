# MLOps RAG Platform

Production-shaped operational layer around an agentic RAG service. The
application is an agentic nutrition assistant (built through an advanced
program); this repository wraps it in the MLOps layer — containerization,
CI/CD, health/eval surfacing, and versioned config — so it reads as both
**AI Engineer** proof (the RAG app) and **MLOps Engineer** proof (the pipeline
around it).

 GSigue/mlops-rag-platform 
![CI](https://github.com/GSigue/mlops-rag-platform/actions/workflows/ci.yml/badge.svg)

**Live URL:** _coming after Step 2 (Azure deploy)._

## Architecture

```
HTTP ──> FastAPI (/query, /health)
              │
              ▼
        LangGraph StateGraph
  expand_query → retrieve_context → craft_response
       → score_groundedness ──(< 0.7, iters left)──> refine_response ─┐
                            └──(ok)──> check_precision                │
       check_precision ──(< 0.7, iters left)──> refine_query → retrieve_context
                       └──(ok)──> END                                 │
                                                                      ▼
                    ChromaDB (persistent /data) + cross-encoder rerank
```

Eval loops are first-class: every response carries `groundedness` and
`precision` scores and the number of refinement `iterations` — the live signals
monitored in Step 4.

## Run locally

```bash
cp .env.example .env          # add your OPENAI_API_KEY
docker compose up --build
curl localhost:8000/health
curl -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"query":"How much fiber should an adult eat daily?"}'
```

### First-run note (no persisted store)

This build starts with an **empty** vector store by design. `/query` returns a
clear "not ingested" message until you build it. To ingest:

```bash
# place source PDFs in ./data (mounted to /data/pdfs), then:
docker compose run --rm app python -m app.retrieval.ingest
```

## Slim build / feature flags

The first image runs on just `OPENAI_API_KEY`. Heavier pieces are off by default
and re-enabled per env flag (see `.env.example`): LlamaParse (`ENABLE_LLAMAPARSE`),
Mem0 (`ENABLE_MEM0`), Llama Guard (`ENABLE_LLAMA_GUARD`), Langfuse (`ENABLE_LANGFUSE`).

## Config / versioning

All tunables live in `app/config/settings.py` (`CONFIG_VERSION`), overridable via
env. This is the seed of the Step 5 model/config registry.

## Build roadmap

- [x] **Step 0** Notebook → runnable repo (Colab deps stripped, secrets to env)
- [x] **Step 1** Containerize (Dockerfile + compose, `/health`, tests, CI)
- [ ] **Step 2** Deploy to Azure Container Apps (live URL)
- [ ] **Step 3** CI/CD deploy stage (green badge end-to-end)
- [ ] **Step 4** Monitoring: Langfuse (eval) + Prometheus/Grafana (latency/errors)
- [ ] **Step 5** Config/model registry: versioned prompts + retrieval config

## Layout

```
app/
  main.py            FastAPI: /query + /health
  agent.py           LangGraph workflow + eval loops
  retrieval/         vector store, rerank, ingestion
  config/            versioned settings
tests/               core suite runs in CI without an API key
.github/workflows/   ci.yml
Dockerfile  docker-compose.yml  .env.example
```
