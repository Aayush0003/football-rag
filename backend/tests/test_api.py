"""API tests: real routes and validation, fake answerer/retrievers behind them."""

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from app import deps
from app.generation.llm import LLMNotConfigured, LLMResponse, TextPart
from app.main import app
from tests.test_generation import HITS, FakeLLM, FakeRetriever, make_answerer


@pytest.fixture
def client():
    deps.get_limiter.cache_clear()  # fresh request limits for every test
    yield TestClient(app)
    app.dependency_overrides.clear()
    deps.get_limiter.cache_clear()


def use_answerer(answerer):
    app.dependency_overrides[deps.get_answerer] = lambda: answerer


def ok_answerer():
    from app.generation.llm import Cite

    resp = LLMResponse(
        [TextPart("Yes.", [Cite(1, "Accessories are permitted")])],
        "end_turn",
        "claude-sonnet-5-5",
        900,
        20,
    )
    answerer, _ = make_answerer(resp)
    return answerer


def test_health_does_not_load_models(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["models_loaded"] is False


def test_ask_returns_answer_citations_and_chunks(client):
    use_answerer(ok_answerer())
    r = client.post("/ask", json={"question": "Can players wear jewellery?", "mode": "hybrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Yes.[2]" and body["grounded"] is True
    assert body["citations"][0]["chunk_id"] == "laws/law-4/s/2"
    assert body["citations"][0]["quotes"] == ["Accessories are permitted"]
    assert [c["chunk_id"] for c in body["chunks"]] == [h.chunk_id for h in HITS]
    assert body["chunks"][0]["title"] == "Law 12 – Title > 1. Section"
    assert "IFAB" in body["attribution"]
    assert body["usage"]["input_tokens"] == 900


def test_ask_passes_filters(client):
    answerer = ok_answerer()
    use_answerer(answerer)
    client.post(
        "/ask",
        json={"question": "jewellery?", "mode": "bm25", "filters": {"chapter": "law_changes"}},
    )
    (call,) = answerer.retriever_for("bm25").calls
    assert call[1].chapter == "law_changes" and call[1].law is None


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "hi"},  # too short
        {"question": "x" * 501},
        {"question": "Is this offside?", "mode": "magic"},
        {"question": "Is this offside?", "filters": {"law": 18}},
        {"question": "Is this offside?", "filters": {"chapter": "glossary"}},
    ],
)
def test_ask_rejects_bad_input(client, payload):
    use_answerer(ok_answerer())
    assert client.post("/ask", json=payload).status_code == 422


def _raising_answerer(exc):
    class Raising(FakeLLM):
        def generate(self, **kwargs):
            raise exc

    answerer, _ = make_answerer(None)
    answerer.llm = Raising(None)
    return answerer


def _status_error(cls, code):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(code, request=request), body=None)


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (LLMNotConfigured("no key"), 503),
        (lambda: _status_error(anthropic.AuthenticationError, 401), 503),
        (lambda: _status_error(anthropic.RateLimitError, 429), 429),
        (lambda: _status_error(anthropic.InternalServerError, 500), 502),
    ],
)
def test_ask_maps_claude_errors(client, exc, status):
    use_answerer(_raising_answerer(exc() if callable(exc) else exc))
    r = client.post("/ask", json={"question": "Is this offside?", "mode": "hybrid"})
    assert r.status_code == status
    assert "detail" in r.json()


def test_debug_retrieve_shows_ranks(client):
    retrievers = {}

    def factory(mode):
        return retrievers.setdefault(mode, FakeRetriever(mode))

    app.dependency_overrides[deps.get_retriever_factory] = lambda: factory
    r = client.get("/debug/retrieve", params={"q": "jewellery", "mode": "bm25", "law": 4, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "bm25" and len(body["chunks"]) == 3
    query, filters, explain = retrievers["bm25"].calls[0]
    assert filters.law == 4 and explain is True


def test_debug_retrieve_rejects_none_mode(client):
    app.dependency_overrides[deps.get_retriever_factory] = lambda: lambda m: FakeRetriever(m)
    assert client.get("/debug/retrieve", params={"q": "abc", "mode": "none"}).status_code == 400
