import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .retrieval import Index, Paper
from .store import Store
from .vector_store import PgVectors

DEMO = Path(__file__).resolve().parents[1] / "data/demo.jsonl"


def load(path: Path, category: str, limit: int) -> list[Paper]:
    papers: dict[str, Paper] = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            identifier, title, abstract = (str(row.get(key) or "").strip()
                                           for key in ("id", "title", "abstract"))
            categories = str(row.get("categories") or "")
            if not (identifier and title and abstract) or (category and category not in categories.split()):
                continue
            papers[identifier] = Paper(identifier, title, abstract, categories)
            if len(papers) >= limit:
                break
    return list(papers.values())


class Research(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(db: Path | None = None, dataset: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(db or Path(os.getenv("ARXIV_RUN_DB", "./runtime/arxiv.sqlite")))
        limit = max(1, min(int(os.getenv("ARXIV_LIMIT", "2000")), 10000))
        papers = load(dataset or Path(os.getenv("ARXIV_DATASET", DEMO)), os.getenv("ARXIV_CATEGORY", ""), limit)
        if not papers:
            raise RuntimeError("Dataset has no matching papers")
        revision = hashlib.sha256(json.dumps([(p.id, p.title, p.abstract) for p in papers],
                                            ensure_ascii=False).encode()).hexdigest()
        vector_search = None
        if dsn := os.getenv("ARXIV_PG_DSN"):
            backend = PgVectors(dsn)
            backend.replace(papers, revision)
            def vector_search(question: str, size: int) -> list[str]:
                return backend.query(question, size, revision)
        app.state.agent = Agent(store, Index(papers), revision, vector_search)
        yield

    app = FastAPI(title="arXiv Evidence Agent", lifespan=lifespan)

    def get_run(run_id: str) -> dict:
        record = app.state.agent.store.get(run_id)
        if record is None:
            raise HTTPException(404, "Run not found")
        return record

    def public(run: dict) -> dict:
        return {"id": run["id"], "state": run["state"], "result": run["result"], "error": run["error"],
                "completed_tools": run["checkpoint"].get("tools", [])}

    @app.get("/health")
    def health():
        return {"ok": True, "papers": len(app.state.agent.index.papers)}

    @app.get("/search")
    def search(query: str, mode: str = "hybrid"):
        index = app.state.agent.index
        if not 1 <= len(query.strip()) <= 500 or mode not in {"keyword", "vector", "hybrid"}:
            raise HTTPException(400, "Invalid query or mode")
        if mode == "keyword":
            ids = index.keyword(query, 8)
        elif mode == "vector":
            ids = app.state.agent.vector(query, 8)
        else:
            ids = Index.fuse(index.keyword(query, 10), app.state.agent.vector(query, 10), limit=8)
        return [{"id": key, "title": index.papers[key].title, "url": index.papers[key].url} for key in ids]

    @app.post("/runs", status_code=202)
    def start(request: Research, tasks: BackgroundTasks):
        question = request.question.strip()
        if len(question) < 3:
            raise HTTPException(400, "Question is too short")
        run_id = app.state.agent.store.create(question)
        tasks.add_task(app.state.agent.run, run_id)
        return {"id": run_id, "state": "queued"}

    @app.get("/runs/{run_id}")
    def status(run_id: str):
        return public(get_run(run_id))

    @app.post("/runs/{run_id}/resume", status_code=202)
    def resume(run_id: str, tasks: BackgroundTasks):
        record = get_run(run_id)
        if record["state"] != "done":
            tasks.add_task(app.state.agent.run, run_id)
        return public(record)

    @app.get("/runs/{run_id}/events")
    def events(run_id: str):
        get_run(run_id)

        def stream():
            previous = None
            end = time.monotonic() + 40
            while time.monotonic() < end:
                record = public(get_run(run_id))
                if record != previous:
                    yield f"event: run\ndata: {json.dumps(record, ensure_ascii=False)}\n\n"
                    previous = record
                if record["state"] in {"done", "failed"}:
                    break
                time.sleep(.25)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
