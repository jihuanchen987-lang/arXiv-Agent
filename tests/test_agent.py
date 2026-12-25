import tempfile
from pathlib import Path
import unittest
import httpx
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import model_claims, verify
from app.main import create_app, DEMO
from app.retrieval import Paper, Index
from app.store import Store


class AgentTests(unittest.TestCase):
    def test_citations_require_a_known_id_and_an_exact_quote(self):
        paper = Paper("demo", "Demo", "Checkpoints limit log scanning after a crash.")
        claims = [{"paper_id": "fake", "quote": paper.abstract},
                  {"paper_id": "demo", "quote": "This is a made-up sentence copied nowhere."},
                  {"paper_id": "demo", "quote": paper.abstract}]
        self.assertEqual([x["quote"] for x in verify([paper], claims)], [paper.abstract])

    def test_rrf_rewards_agreement(self):
        self.assertEqual(Index.fuse(["a", "b"], ["b", "c"], limit=3)[0], "b")

    def test_run_and_sse(self):
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp) / "runs.sqlite", DEMO)) as http:
            self.assertEqual(http.get("/health").json()["papers"], 3)
            run = http.post("/runs", json={"question": "write-ahead logging checkpoints"}).json()
            result = http.get("/runs/" + run["id"]).json()
            self.assertEqual(result["result"]["status"], "evidence_found")
            self.assertEqual(result["result"]["evidence"][0]["paper_id"], "demo-wal")
            self.assertIn("event: run", http.get("/runs/" + run["id"] + "/events").text)
            run = http.post("/runs", json={"question": "zzzzzzzz"}).json()
            self.assertEqual(http.get("/runs/" + run["id"]).json()["result"]["status"], "insufficient_evidence")

    def test_failed_model_reuses_completed_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp) / "runs.sqlite", DEMO)) as http:
            with patch("app.agent.model_claims", side_effect=ValueError):
                run = http.post("/runs", json={"question": "checkpoint log"}).json()
            path = "/runs/" + run["id"]
            self.assertEqual(http.get(path).json()["completed_tools"], ["keyword_search", "vector_search"])
            self.assertEqual(http.get(path).json()["state"], "failed")
            with patch.object(Index, "keyword", side_effect=AssertionError("retrieval should not rerun")):
                http.post(path + "/resume")
            self.assertEqual(http.get(path).json()["state"], "done")

    def test_model_tool_cannot_read_outside_retrieval(self):
        paper = Paper("allowed", "Example", "A valid excerpt of a synthetic paper.")
        messages = [
            {"tool_calls": [{"id": "t1", "type": "function", "function": {
                "name": "read_abstracts", "arguments": '{"ids":["allowed","outside"]}'}}]},
            {"content": '{"claims":[]}'},
        ]
        def provider(url, **request):
            if request["json"]["messages"][-1]["role"] == "tool":
                payload = request["json"]["messages"][-1]["content"]
                self.assertIn("allowed", payload)
                self.assertNotIn("outside", payload)
            return httpx.Response(200, json={"choices": [{"message": messages.pop(0)}]},
                                  request=httpx.Request("POST", url))
        with patch.dict("os.environ", {"ARXIV_LLM_BASE_URL": "https://example.com",
                                      "ARXIV_LLM_KEY": "mock", "ARXIV_LLM_MODEL": "mock"}):
            with patch("app.agent.httpx.post", side_effect=provider):
                self.assertEqual(model_claims("a valid excerpt", [paper]), [])

    def test_expired_worker_cannot_overwrite_new_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "runs.sqlite")
            run = store.create("question")
            self.assertTrue(store.claim(run, "old"))
            with store.connect() as db:
                db.execute("UPDATE runs SET lease=0 WHERE id=?", (run,))
            self.assertTrue(store.claim(run, "new"))
            self.assertFalse(store.finish(run, "old", {"bad": True}))
            self.assertTrue(store.finish(run, "new", {"ok": True}))
