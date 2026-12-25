import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, question TEXT NOT NULL, state TEXT NOT NULL,
                    checkpoint TEXT NOT NULL DEFAULT '{}', result TEXT, error TEXT,
                    owner TEXT, lease REAL NOT NULL DEFAULT 0
                )
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, question: str) -> str:
        run_id = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO runs(id,question,state) VALUES (?,?,'queued')", (run_id, question))
        return run_id

    def get(self, run_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            return None
        run = dict(row)
        run["checkpoint"] = json.loads(run["checkpoint"])
        run["result"] = json.loads(run["result"]) if run["result"] else None
        return run

    def claim(self, run_id: str, owner: str) -> bool:
        now = time.time()
        with self.connect() as db:
            return db.execute("""
                UPDATE runs SET state='running',owner=?,lease=?,error=NULL WHERE id=?
                AND (state IN ('queued','failed') OR (state='running' AND lease < ?))
            """, (owner, now + 120, run_id, now)).rowcount == 1

    def checkpoint(self, run_id: str, owner: str, values: dict) -> bool:
        now = time.time()
        with self.connect() as db:
            return db.execute("""
                UPDATE runs SET checkpoint=?,lease=? WHERE id=? AND owner=? AND state='running' AND lease >= ?
            """, (json.dumps(values, ensure_ascii=False), now + 120, run_id, owner, now)).rowcount == 1

    def finish(self, run_id: str, owner: str, result: dict | None = None, error: str | None = None) -> bool:
        now = time.time()
        with self.connect() as db:
            return db.execute("""
                UPDATE runs SET state=?,result=?,error=?,owner=NULL,lease=0
                WHERE id=? AND owner=? AND state='running' AND lease >= ?
            """, ("failed" if error else "done", json.dumps(result), error, run_id, owner, now)).rowcount == 1
