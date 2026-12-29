"""All settings come from environment variables (or a .env file), never from hardcoded values."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["none", "bm25", "dense", "hybrid", "hybrid_rerank"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Secrets: optional at startup so /health and tests work without them.
    anthropic_api_key: SecretStr | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None

    # Qdrant
    qdrant_collection: str = "football_rules"

    # Models
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    answer_model: str = "claude-sonnet-5-5"
    cheap_model: str = "claude-haiku-5-5"
    model_cache_dir: str = ".fastembed_cache"  # local model files (git-ignored)
    model_threads: int | None = None  # ONNX threads per model; None = all cores. Render: 1
    rerank_batch_size: int = 64  # pairs scored at once; smaller = less memory, a bit slower

    # Answer generation
    answer_effort: str = "low"  # low | medium | high | xhigh | max
    answer_max_tokens: int = 16000
    answer_price_in_per_mtok: float = 2.0  # USD per million input tokens (Sonnet 5.5)
    answer_price_out_per_mtok: float = 10.0  # USD per million output tokens (Sonnet 5.5)

    # API
    preload_models: bool = False  # load embedding/rerank models at startup (True in prod)
    cors_origins: list[str] = ["http://localhost:5173"]
    enable_docs: bool = True  # /docs and /openapi.json; off on the public server
    trusted_proxy_hops: int = 0  # proxies that add X-Forwarded-For; Cloud Run: 1
    max_body_bytes: int = 16_384  # larger requests are refused before they are read

    # Request limits (per client IP unless "global"). One instance, so counts are exact.
    ask_per_ip_per_minute: int = 10
    ask_per_ip_per_day: int = 100
    ask_global_per_day: int = 1000  # caps Claude spending and compute however many IPs a bot uses
    retrieve_per_ip_per_minute: int = 30
    retrieve_global_per_day: int = 5000

    # Chunking (by structure; these only cap the size)
    chunk_max_chars: int = 1500  # ~350 tokens, well under the 512-token model limits
    chunk_overlap_max_chars: int = 300  # repeat the last paragraph if it is this short

    # Retrieval
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    prefetch_k: int = 50  # candidates from each of dense and sparse
    rrf_k: int = 60  # RRF constant: score = sum(1 / (rrf_k + rank)), rank from 0
    fused_k: int = 30  # kept after RRF fusion
    final_k: int = 6  # kept after reranking, sent to the LLM


@lru_cache
def get_settings() -> Settings:
    return Settings()
