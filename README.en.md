# arXiv Research and Evidence Verification Agent

[中文](README.md) · **English**

A research assistant for paper abstracts. It combines keyword and vector retrieval, merges their rankings, reads the selected abstracts, and verifies quotes before returning evidence with source IDs. The API includes background runs, durable checkpoints, SSE updates, and optional model-backed evidence selection.

**Stack** · Python · FastAPI · SQLite · BM25 · RRF · PostgreSQL / pgvector (optional) · SSE

## Local quick start

Use Python 3.11 or later. The default mode uses three synthetic abstracts, so it can run without a model API key or a separate database service.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

```bash
curl 'http://127.0.0.1:8000/search?query=write-ahead%20logging&mode=hybrid'

curl -X POST 'http://127.0.0.1:8000/runs' \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does write-ahead logging use checkpoints?"}'

# Replace <id> with the ID returned when the run was created
curl -N 'http://127.0.0.1:8000/runs/<id>/events'
curl 'http://127.0.0.1:8000/runs/<id>'
```

The sample search should return `demo-wal`. Its URL is null because the abstract is synthetic. A real arXiv ID produces a source link. If no candidate supplies usable evidence, the run returns `insufficient_evidence`.

## API and run states

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Report the number of indexed papers. |
| `GET /search` | Search with `query`. Select `keyword`, `vector`, or `hybrid` mode. |
| `POST /runs` | Schedule a research run and return HTTP 202. |
| `GET /runs/{id}` | Read progress, completed tools, result, or error. |
| `GET /runs/{id}/events` | Stream state changes for up to about 40 seconds. Clients can reconnect. |
| `POST /runs/{id}/resume` | Resume a failed, queued, or lease-expired run. Completed runs return their existing state. |

## Workflow

1. **Retrieve candidates.** BM25 searches titles and abstracts. A vector representation based on hashed word and character features produces another candidate list. Reciprocal Rank Fusion (RRF) combines the rankings. The hashed vector is a lightweight offline baseline.
2. **Select quotes.** The default extractor matches question terms against sentences. In model mode, a scoped `read_abstracts` tool allows access only to retrieved papers. The model emits a `paper_id` and verbatim `quote` for each evidence item.
3. **Verify citations.** The verifier checks that each ID came from the current retrieval run and that the quote occurs in its abstract. This establishes traceability. Whether a quote sufficiently supports a broader conclusion still requires review.
4. **Persist and recover.** SQLite stores retrieved candidates and extracted evidence as checkpoints. A worker claims the run with a lease and conditional updates. Resuming skips completed stages for the same dataset revision, and an expired worker cannot overwrite the newer attempt.

## Import real arXiv abstracts

Download the JSONL snapshot from the [arXiv dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv). The importer reads it line by line. By default, it indexes up to 2,000 documents, with an optional filter for an exact arXiv category.

```bash
ARXIV_DATASET=./data/arxiv-metadata-oai-snapshot.json \
ARXIV_CATEGORY=cs.DB ARXIV_LIMIT=2000 \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Follow the dataset license for the original snapshot. The repository provides synthetic abstracts. This version targets subsets because the in-process index uses memory proportional to the number of indexed papers.

### Optional PostgreSQL and pgvector

```bash
python -m pip install -r requirements-pg.txt
docker compose up -d postgres
ARXIV_PG_DSN='postgresql://arxiv:arxiv_local@127.0.0.1:5432/arxiv' \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

With a DSN configured, PostgreSQL stores and queries the vectors. BM25 and task checkpoints remain local. Vector entries are keyed by dataset revision to keep different corpora separate.

### Optional model provider

Set `ARXIV_LLM_BASE_URL`, `ARXIV_LLM_KEY`, and `ARXIV_LLM_MODEL` to enable a Chat Completions-compatible provider. Keep the key in your environment. In model mode, the question and candidate abstract excerpts are sent to the configured endpoint. A provider error leaves the retrieval checkpoint available for a retry.

## Evaluation and verification scope

Local tests cover ranking fusion, fabricated quote rejection, SSE, insufficient evidence, checkpoint recovery, stale worker protection, and tool access restricted to retrieved papers. To compare search quality, run each retrieval mode on the same labeled queries and record Recall@K, the share of locatable quotes, and P95 latency. The repository has no full-corpus benchmark results. Run the service on the loopback interface for the local demo.
