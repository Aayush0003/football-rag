"""Question -> retrieval -> Claude -> answer with checked citations.

Flow for a retrieval mode:
  1. retrieve the top chunks (mode = dense | bm25 | hybrid | hybrid_rerank)
  2. send them to Claude as numbered documents with citations enabled
  3. turn Claude's cited text blocks into "answer text [1][3]" plus a citation list that maps
     each [n] to its chunk (Law, section, pages, url) and the exact quoted text
For mode "none" (the no-retrieval baseline) step 1 is skipped and a different prompt is used;
the answer then has no citations by construction.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.config import Settings
from app.generation.llm import LLM, LLMResponse
from app.generation.prompt_loader import load_prompt
from app.retrieval.retriever import Filters, Hit, Retriever

log = logging.getLogger(__name__)

IDK = "I don't know based on the Laws of the Game."


@dataclass
class Citation:
    n: int  # the number shown in the answer text, [n]
    chunk_id: str
    title: str
    law: int | None
    section: str | None
    page_start: int
    page_end: int
    url: str
    quotes: list[str] = field(default_factory=list)  # exact text Claude cited


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    grounded: bool  # answered with at least one citation
    idk: bool  # said it does not know
    refused: bool
    truncated: bool
    citations: list[Citation]
    hits: list[Hit]
    model: str | None
    prompt_version: str
    timings_ms: dict[str, float]
    usage: dict[str, float]


def document_title(hit: Hit) -> str:
    """Heading path plus pages, e.g. 'Law 12 – Fouls and Misconduct > 1. … (p. 115)'."""
    p = hit.payload
    heading = hit.text.split("\n", 1)[0]
    pages = (
        f"p. {p['page_start']}"
        if p["page_start"] == p["page_end"]
        else (f"pp. {p['page_start']}–{p['page_end']}")
    )
    return f"{heading} ({pages})"


def build_documents(hits: list[Hit]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.text},
            "title": document_title(h),
            "context": f"{h.payload['source']}. {h.payload['license']}",
            "citations": {"enabled": True},
        }
        for h in hits
    ]


def assemble(response: LLMResponse, hits: list[Hit]) -> tuple[str, list[Citation]]:
    """Answer text with [n] markers after each cited passage, and the citation list.
    Numbers follow the document order sent to Claude, so [1] is the top-ranked chunk."""
    text = ""
    by_n: dict[int, Citation] = {}
    for part in response.parts:
        text += part.text
        markers = []
        for cite in part.citations:
            if not 0 <= cite.document_index < len(hits):
                log.warning("citation to unknown document index %s", cite.document_index)
                continue
            n = cite.document_index + 1
            if n not in by_n:
                h = hits[cite.document_index]
                by_n[n] = Citation(
                    n=n,
                    chunk_id=h.chunk_id,
                    title=document_title(h),
                    law=h.payload.get("law"),
                    section=h.payload.get("section"),
                    page_start=h.payload["page_start"],
                    page_end=h.payload["page_end"],
                    url=h.payload["url"],
                )
            if cite.cited_text not in by_n[n].quotes:
                by_n[n].quotes.append(cite.cited_text)
            if n not in markers:
                markers.append(n)
        if markers:
            text = text.rstrip() + "".join(f"[{n}]" for n in markers) + " "
    return text.strip(), sorted(by_n.values(), key=lambda c: c.n)


class Answerer:
    def __init__(
        self,
        retriever_for: Callable[[str], Retriever],
        llm: LLM,
        settings: Settings,
    ):
        self.retriever_for = retriever_for
        self.llm = llm
        self.s = settings

    def ask(self, question: str, mode: str | None = None, filters: Filters | None = None) -> Answer:
        mode = mode or self.s.retrieval_mode
        start = time.perf_counter()
        timings: dict[str, float] = {}

        hits: list[Hit] = []
        if mode != "none":
            result = self.retriever_for(mode).search(question, filters=filters, explain=True)
            hits = result.hits
            timings["retrieve_ms"] = result.extra.get("retrieve_ms", result.latency_ms)
            if "rerank_ms" in result.extra:
                timings["rerank_ms"] = result.extra["rerank_ms"]

        prompt_name = "answer_no_retrieval" if mode == "none" else "answer_grounded"
        prompt = load_prompt(prompt_name, idk=IDK)
        content = [*build_documents(hits), {"type": "text", "text": question}]

        t_llm = time.perf_counter()
        response = self.llm.generate(
            system=prompt.text,
            content=content,
            model=self.s.answer_model,
            max_tokens=self.s.answer_max_tokens,
            effort=self.s.answer_effort,
        )
        timings["llm_ms"] = (time.perf_counter() - t_llm) * 1000
        timings["total_ms"] = (time.perf_counter() - start) * 1000

        refused = response.stop_reason == "refusal"
        text, citations = assemble(response, hits)
        if refused:
            text = "Claude declined to answer this question."
            citations = []
        idk = IDK.lower().rstrip(".") in text.lower()
        cost = (
            response.input_tokens * self.s.answer_price_in_per_mtok
            + response.output_tokens * self.s.answer_price_out_per_mtok
        ) / 1_000_000

        answer = Answer(
            question=question,
            answer=text,
            mode=mode,
            grounded=bool(citations) and not idk and not refused,
            idk=idk,
            refused=refused,
            truncated=response.stop_reason == "max_tokens",
            citations=citations,
            hits=hits,
            model=response.model,
            prompt_version=f"{prompt.name}@{prompt.version}",
            timings_ms={k: round(v, 1) for k, v in timings.items()},
            usage={
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": round(cost, 6),
                "fallback_used": response.fallback_used,
            },
        )
        log.info(
            "ask mode=%s grounded=%s idk=%s refused=%s chunks=%s cited=%s timings=%s usage=%s",
            mode,
            answer.grounded,
            idk,
            refused,
            [(h.chunk_id, round(h.score, 4)) for h in hits],
            [c.chunk_id for c in citations],
            answer.timings_ms,
            answer.usage,
        )
        return answer
