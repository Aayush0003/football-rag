"""Request and response shapes for the API (validated by FastAPI / pydantic)."""

from typing import Literal

from pydantic import BaseModel, Field

from app.config import RetrievalMode
from app.generation.answerer import Answer
from app.retrieval.retriever import Filters, Hit


class FiltersIn(BaseModel):
    chapter: Literal["laws", "law_changes"] | None = None
    law: int | None = Field(default=None, ge=1, le=17)

    def to_filters(self) -> Filters | None:
        if self.chapter is None and self.law is None:
            return None
        return Filters(chapter=self.chapter, law=self.law)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: RetrievalMode | None = None  # default: RETRIEVAL_MODE from settings
    filters: FiltersIn | None = None


class HitOut(BaseModel):
    chunk_id: str
    rank: int
    score: float
    title: str
    law: int | None
    section: str | None
    chapter: str
    page_start: int
    page_end: int
    url: str
    text: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
    first_stage_rank: int | None = None

    @classmethod
    def from_hit(cls, h: Hit) -> "HitOut":
        p = h.payload
        return cls(
            chunk_id=h.chunk_id,
            rank=h.rank,
            score=h.score,
            title=h.text.split("\n", 1)[0],
            law=p.get("law"),
            section=p.get("section"),
            chapter=p["chapter"],
            page_start=p["page_start"],
            page_end=p["page_end"],
            url=p["url"],
            text=h.text,
            dense_rank=h.dense_rank,
            bm25_rank=h.bm25_rank,
            rerank_score=h.rerank_score,
            first_stage_rank=h.first_stage_rank,
        )


class CitationOut(BaseModel):
    n: int
    chunk_id: str
    title: str
    law: int | None
    section: str | None
    page_start: int
    page_end: int
    url: str
    quotes: list[str]


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    grounded: bool
    idk: bool
    refused: bool
    truncated: bool
    citations: list[CitationOut]
    chunks: list[HitOut]
    model: str | None
    prompt_version: str
    timings_ms: dict[str, float]
    usage: dict[str, float | bool]
    attribution: str = (
        "Rules text: IFAB Laws of the Game 2026/27, © The IFAB. "
        "https://www.theifab.com/laws-of-the-game-documents/"
    )

    @classmethod
    def from_answer(cls, a: Answer) -> "AskResponse":
        return cls(
            question=a.question,
            answer=a.answer,
            mode=a.mode,
            grounded=a.grounded,
            idk=a.idk,
            refused=a.refused,
            truncated=a.truncated,
            citations=[CitationOut(**vars(c)) for c in a.citations],
            chunks=[HitOut.from_hit(h) for h in a.hits],
            model=a.model,
            prompt_version=a.prompt_version,
            timings_ms=a.timings_ms,
            usage=a.usage,
        )


class RetrieveResponse(BaseModel):
    query: str
    mode: str
    latency_ms: float
    extra: dict[str, float]
    chunks: list[HitOut]
