"""Answer generation tests with a fake Claude client (free, offline)."""

import os
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.generation.answerer import IDK, Answerer, assemble, build_documents, document_title
from app.generation.llm import (
    FALLBACK_BETA,
    AnthropicLLM,
    Cite,
    LLMResponse,
    TextPart,
    to_llm_response,
)
from app.generation.prompt_loader import load_prompt
from app.retrieval.retriever import Filters, Hit, SearchResult


def hit(i: int, law: int, text: str, pages=(100, 100)) -> Hit:
    return Hit(
        chunk_id=f"laws/law-{law}/s/{i}",
        rank=i,
        score=1 / i,
        payload={
            "chunk_id": f"laws/law-{law}/s/{i}",
            "text": f"Law {law} – Title > 1. Section\n\n{text}",
            "law": law,
            "section": "1. Section",
            "chapter": "laws",
            "page_start": pages[0],
            "page_end": pages[1],
            "url": "https://www.theifab.com/laws-of-the-game-documents/",
            "source": "IFAB Laws of the Game 2026/27",
            "license": "© The IFAB 2026.",
        },
    )


HITS = [
    hit(1, 12, "Reckless is when a player acts with disregard … and must be cautioned."),
    hit(2, 4, "Accessories are permitted if they are not dangerous.", pages=(67, 68)),
    hit(3, 7, "The match lasts two equal halves of 45 minutes."),
]


class FakeRetriever:
    def __init__(self, mode, hits=HITS):
        self.mode, self.hits, self.calls = mode, hits, []

    def search(self, query, filters=None, limit=None, explain=False):
        self.calls.append((query, filters, explain))
        return SearchResult(self.hits, self.mode, 12.0, extra={"retrieve_ms": 10.0})


class FakeLLM:
    def __init__(self, response: LLMResponse):
        self.response, self.calls = response, []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def llm_response(parts, stop="end_turn", tin=1000, tout=100) -> LLMResponse:
    return LLMResponse(parts, stop, "claude-sonnet-5-5", tin, tout)


def make_answerer(response, retrievers=None):
    retrievers = retrievers if retrievers is not None else {}

    def retriever_for(mode):
        return retrievers.setdefault(mode, FakeRetriever(mode))

    return Answerer(retriever_for, FakeLLM(response), Settings(_env_file=None)), retrievers


# --- prompts ------------------------------------------------------------------------------


def test_prompts_load_with_idk_sentence_and_version():
    p = load_prompt("answer_grounded", idk=IDK)
    assert IDK in p.text and "{idk}" not in p.text
    assert len(p.version) == 8
    assert load_prompt("answer_no_retrieval", idk=IDK).version != p.version


# --- documents and citation assembly --------------------------------------------------------


def test_documents_are_in_hit_order_with_titles_and_citations_on():
    docs = build_documents(HITS)
    assert [d["source"]["data"] for d in docs] == [h.text for h in HITS]
    assert docs[0]["title"] == "Law 12 – Title > 1. Section (p. 100)"
    assert docs[1]["title"].endswith("(pp. 67–68)")
    assert all(d["citations"] == {"enabled": True} for d in docs)
    assert document_title(HITS[1]) == docs[1]["title"]


def test_assemble_adds_markers_and_maps_citations_to_chunks():
    resp = llm_response(
        [
            TextPart("A reckless tackle is cautioned"),
            TextPart(" (yellow card)", [Cite(0, "must be cautioned")]),
            TextPart(". Halves last 45 minutes.", [Cite(2, "two equal halves of 45 minutes")]),
        ]
    )
    text, cites = assemble(resp, HITS)
    assert text == "A reckless tackle is cautioned (yellow card)[1] . Halves last 45 minutes.[3]"
    assert [(c.n, c.chunk_id, c.law) for c in cites] == [
        (1, "laws/law-12/s/1", 12),
        (3, "laws/law-7/s/3", 7),
    ]
    assert cites[0].quotes == ["must be cautioned"]


def test_assemble_dedupes_and_ignores_bad_indexes():
    resp = llm_response(
        [TextPart("x", [Cite(1, "a"), Cite(1, "a"), Cite(1, "b"), Cite(9, "ghost")])]
    )
    text, cites = assemble(resp, HITS)
    assert text == "x[2]"
    assert len(cites) == 1 and cites[0].quotes == ["a", "b"]


# --- the Answerer ---------------------------------------------------------------------------


def test_grounded_answer_end_to_end():
    resp = llm_response(
        [TextPart("Yes, if not dangerous.", [Cite(1, "Accessories are permitted")])]
    )
    answerer, retrievers = make_answerer(resp)
    a = answerer.ask("Can players wear jewellery?", mode="hybrid", filters=Filters(law=4))

    assert a.grounded and not a.idk and not a.refused
    assert a.answer == "Yes, if not dangerous.[2]"
    assert a.citations[0].chunk_id == "laws/law-4/s/2"
    assert a.mode == "hybrid" and a.prompt_version.startswith("answer_grounded@")
    assert retrievers["hybrid"].calls == [("Can players wear jewellery?", Filters(law=4), True)]

    call = answerer.llm.calls[0]
    assert call["model"] == "claude-sonnet-5-5" and call["effort"] == "low"
    assert len(call["content"]) == 4  # 3 documents + the question
    assert call["content"][-1] == {"type": "text", "text": "Can players wear jewellery?"}
    assert set(a.timings_ms) == {"retrieve_ms", "llm_ms", "total_ms"}
    # 1000 in × $2/M + 100 out × $10/M
    assert a.usage["cost_usd"] == pytest.approx(0.003)


def test_no_retrieval_baseline_sends_no_documents():
    resp = llm_response([TextPart("Each half lasts 45 minutes.")])
    answerer, retrievers = make_answerer(resp)
    a = answerer.ask("How long is a half?", mode="none")
    assert retrievers == {}  # no retriever was even created
    assert a.hits == [] and a.citations == []
    assert not a.grounded  # nothing to cite, by design
    assert a.prompt_version.startswith("answer_no_retrieval@")
    assert answerer.llm.calls[0]["content"] == [{"type": "text", "text": "How long is a half?"}]


def test_idk_is_detected_and_not_grounded():
    answerer, _ = make_answerer(llm_response([TextPart(IDK + " The documents cover equipment.")]))
    a = answerer.ask("Who won the 2022 World Cup?", mode="hybrid")
    assert a.idk and not a.grounded


def test_refusal_is_reported():
    answerer, _ = make_answerer(llm_response([], stop="refusal"))
    a = answerer.ask("something", mode="hybrid")
    assert a.refused and not a.grounded and a.citations == []


def test_truncation_is_reported():
    answerer, _ = make_answerer(llm_response([TextPart("partial", [Cite(0, "x")])], "max_tokens"))
    assert answerer.ask("q?", mode="dense").truncated


def test_default_mode_comes_from_settings():
    answerer, retrievers = make_answerer(llm_response([TextPart("ok")]))
    answerer.ask("question?")
    assert list(retrievers) == [Settings(_env_file=None).retrieval_mode]


# --- the Anthropic adapter (no network) ----------------------------------------------------------


def test_request_has_documents_effort_and_fallbacks():
    llm = AnthropicLLM(client=object())
    kw = llm.request_kwargs(
        system="sys",
        content=[{"type": "text", "text": "q"}],
        model="m",
        max_tokens=10,
        effort="low",
    )
    assert kw["messages"] == [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert "temperature" not in kw and "thinking" not in kw
    assert "fallbacks" not in AnthropicLLM(client=object(), use_fallbacks=False).request_kwargs(
        system="s", content=[], model="m", max_tokens=1, effort="low"
    )


def test_missing_credentials_become_llm_not_configured():
    from app.generation.llm import LLMNotConfigured

    def create(**_):
        raise TypeError('"Could not resolve authentication method. Expected one of api_key"')

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    with pytest.raises(LLMNotConfigured):
        AnthropicLLM(client=client).generate(
            system="s", content=[], model="m", max_tokens=1, effort="low"
        )


def test_sdk_response_is_converted():
    sdk = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Yes", citations=None),
            SimpleNamespace(
                type="text",
                text=" if covered",
                citations=[SimpleNamespace(document_index=1, cited_text="safely covered")],
            ),
        ],
        stop_reason="end_turn",
        stop_details=None,
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=50, output_tokens=7, iterations=None),
        _request_id="req_1",
    )
    r = to_llm_response(sdk)
    assert r.text == "Yes if covered"
    assert r.parts[1].citations == [Cite(1, "safely covered")]
    assert (r.input_tokens, r.output_tokens, r.request_id) == (50, 7, "req_1")
    assert not r.fallback_used


def test_fallback_and_refusal_details_are_read():
    sdk = SimpleNamespace(
        content=[SimpleNamespace(type="fallback")],
        stop_reason="refusal",
        stop_details=SimpleNamespace(category="cyber"),
        model="m",
        usage=SimpleNamespace(input_tokens=1, output_tokens=0, iterations=None),
    )
    r = to_llm_response(sdk)
    assert r.fallback_used and r.refusal_category == "cyber"


# --- real Claude (skipped without credentials) ---------------------------------------------


def _has_credentials() -> bool:
    from app.config import get_settings

    return bool(os.environ.get("ANTHROPIC_API_KEY") or get_settings().anthropic_api_key)


@pytest.mark.llm
@pytest.mark.skipif(not _has_credentials(), reason="no Anthropic credentials (ANTHROPIC_API_KEY)")
def test_real_claude_grounded_answer(real_index):
    from app.config import get_settings
    from app.deps import get_llm
    from app.retrieval.retriever import QdrantRetriever
    from tests.conftest import REAL_COLLECTION

    client, embedder, _ = real_index
    s = get_settings()
    answerer = Answerer(
        lambda mode: QdrantRetriever(client, embedder, REAL_COLLECTION, mode), get_llm(), s
    )
    a = answerer.ask("Can players wear jewellery?", mode="hybrid")
    assert a.grounded, a.answer
    assert any(c.law == 4 for c in a.citations)
    assert all(
        q in c_hit.text
        for c in a.citations
        for q in c.quotes
        for c_hit in a.hits
        if c_hit.chunk_id == c.chunk_id
    )
