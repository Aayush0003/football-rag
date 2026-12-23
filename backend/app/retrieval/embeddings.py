"""Turn text into the two vectors each chunk is stored with.

- Dense  (e.g. BAAI/bge-small-en-v1.5): a 384-number vector for meaning.
- Sparse (Qdrant/bm25): word ids with weights, for exact-word matching.
Both run locally through FastEmbed (ONNX, CPU); models download once into the cache dir.

Documents and queries are embedded differently on purpose:
- bge adds a "search for passages" instruction to queries;
- BM25 weighs a document's words by how often they appear (term frequency), while a query's
  words all get weight 1. The rarity part (IDF) is added by Qdrant at search time.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from fastembed import SparseTextEmbedding, TextEmbedding

from app.config import Settings


@dataclass
class Sparse:
    indices: list[int]
    values: list[float]


class Embedder(Protocol):
    """What the indexer and retriever need; tests can pass a small fake."""

    dense_size: int

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[Sparse]]: ...

    def embed_query(self, text: str) -> tuple[list[float], Sparse]: ...


def _sparse(items: Iterable) -> list[Sparse]:
    return [Sparse(e.indices.tolist(), e.values.tolist()) for e in items]


class FastEmbedder:
    def __init__(self, settings: Settings):
        opts = {"cache_dir": settings.model_cache_dir, "threads": settings.model_threads}
        self.dense_model = TextEmbedding(settings.dense_model, **opts)
        self.sparse_model = SparseTextEmbedding(settings.sparse_model, **opts)
        self.dense_size = self.dense_model.embedding_size

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[Sparse]]:
        dense = [v.tolist() for v in self.dense_model.passage_embed(texts)]
        sparse = _sparse(self.sparse_model.passage_embed(texts))
        return dense, sparse

    def embed_query(self, text: str) -> tuple[list[float], Sparse]:
        dense = next(iter(self.dense_model.query_embed(text))).tolist()
        sparse = _sparse(self.sparse_model.query_embed(text))[0]
        return dense, sparse
