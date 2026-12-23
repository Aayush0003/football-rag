"""Shared test helpers: a fake embedder, a chunk factory, and the real-model index."""

import hashlib
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest.chunker import Chunk
from app.retrieval.embeddings import Sparse

PDF = Path(__file__).resolve().parents[1] / "data/raw/laws_of_the_game_2026_27_en.pdf"
REAL_COLLECTION = "rules"


class FakeEmbedder:
    """Deterministic 8-dim vectors from a hash; sparse = one id per distinct word."""

    dense_size = 8

    def _dense(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in h[:8]]

    def _sparse(self, text: str) -> Sparse:
        ids = sorted(
            {int(hashlib.md5(w.lower().encode()).hexdigest()[:6], 16) for w in text.split()}
        )
        return Sparse(ids, [1.0] * len(ids))

    def embed_documents(self, texts):
        return [self._dense(t) for t in texts], [self._sparse(t) for t in texts]

    def embed_query(self, text):
        return self._dense(text), self._sparse(text)


def make_chunk(i: int, law: int = 1, text: str | None = None, chapter: str = "laws") -> Chunk:
    return Chunk(
        chunk_id=f"{chapter}/law-{law}/sec/{i}",
        text=text or f"Law {law} chunk number {i}",
        source_type="rules",
        chapter=chapter,
        part=None,
        law=law,
        law_title="Title",
        section="1. Sec",
        subsections=[],
        page_start=10,
        page_end=11,
        source="IFAB Laws of the Game 2026/27",
        url="https://www.theifab.com/laws-of-the-game-documents/",
        license="© The IFAB 2026.",
    )


@pytest.fixture(scope="session")
def real_index():
    """All real chunks, embedded with the real models, in an in-memory Qdrant (built once)."""
    if not PDF.exists():
        pytest.skip("run: python -m scripts.download_laws")
    from app.retrieval.embeddings import FastEmbedder
    from app.retrieval.indexer import index_chunks
    from scripts.build_chunks import build_rules_chunks

    embedder = FastEmbedder(Settings(_env_file=None))
    client = QdrantClient(":memory:")
    chunks = build_rules_chunks(PDF)
    index_chunks(client, embedder, chunks, REAL_COLLECTION)
    return client, embedder, chunks
