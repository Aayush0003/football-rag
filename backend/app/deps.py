"""Shared, lazily created objects for the API (one of each per process).

Models are loaded on first use, or at startup when PRELOAD_MODELS=true. Tests replace these
with fakes through FastAPI's dependency_overrides.
"""

from functools import cache

from app.config import get_settings
from app.generation.answerer import Answerer
from app.generation.llm import LLM, AnthropicLLM
from app.retrieval.retriever import Retriever, build_retriever


@cache
def get_qdrant():
    from app.retrieval.qdrant_store import get_client

    return get_client(get_settings())


@cache
def get_embedder():
    from app.retrieval.embeddings import FastEmbedder

    return FastEmbedder(get_settings())


@cache
def get_reranker():
    from app.retrieval.reranker import CrossEncoderReranker

    return CrossEncoderReranker(get_settings())


@cache
def get_retriever(mode: str) -> Retriever:
    s = get_settings().model_copy(update={"retrieval_mode": mode})
    reranker = get_reranker() if mode == "hybrid_rerank" else None
    return build_retriever(s, get_qdrant(), get_embedder(), reranker)


@cache
def get_llm() -> LLM:
    key = get_settings().anthropic_api_key
    return AnthropicLLM(key.get_secret_value() if key else None)


@cache
def get_limiter():
    from app.security import RateLimiter, rules_from_settings

    return RateLimiter(rules_from_settings(get_settings()))


def get_retriever_factory():
    """Dependency for routes that pick the mode per request."""
    return get_retriever


def get_answerer() -> Answerer:
    return Answerer(get_retriever, get_llm(), get_settings())


def models_loaded() -> bool:
    return get_embedder.cache_info().currsize > 0


def preload() -> None:
    get_embedder()
    if get_settings().retrieval_mode == "hybrid_rerank":
        get_reranker()
