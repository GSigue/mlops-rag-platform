"""Tests that run in CI without an OpenAI key.

They exercise config, the score parser, the cold-start /health path, and the
conditional-edge logic — the parts that don't call the LLM.
"""
import os

os.environ.setdefault("OPENAI_API_KEY", "")  # keep health endpoint honest

from fastapi.testclient import TestClient  # noqa: E402

from app.config import config  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "store_populated" in body
    assert body["config"]["max_iterations"] == config.max_iterations


def test_query_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.post("/query", json={"query": "is fiber good?"})
    assert r.status_code == 503


def test_query_validation():
    r = client.post("/query", json={"query": ""})
    assert r.status_code == 422


def test_score_parser():
    pytest = __import__("pytest")
    try:
        from app.agent import _score
    except ModuleNotFoundError:
        pytest.skip("langchain stack not installed")

    assert _score("0.85") == 0.85
    assert _score("Score: 90") == 0.9       # >1 treated as percentage
    assert _score("no number", default=0.5) == 0.5


def test_groundedness_edge_logic():
    pytest = __import__("pytest")
    try:
        from app.agent import after_groundedness
    except ModuleNotFoundError:
        pytest.skip("langchain stack not installed")

    high = {"store_empty": False, "groundedness": 0.95, "iterations": 0}
    low = {"store_empty": False, "groundedness": 0.1, "iterations": 0}
    maxed = {"store_empty": False, "groundedness": 0.1, "iterations": config.max_iterations}

    assert after_groundedness(high) == "check_precision"
    assert after_groundedness(low) == "refine_response"
    assert after_groundedness(maxed) == "check_precision"
