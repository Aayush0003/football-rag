"""Write chunks into Qdrant: two vectors + metadata per chunk.

Re-running is safe:
  - each point id is derived from the chunk_id, so the same chunk overwrites itself;
  - points whose chunk no longer exists (e.g. after a chunking change) are deleted.
"""

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.ingest.chunker import Chunk
from app.retrieval.embeddings import Embedder
from app.retrieval.qdrant_store import DENSE_VECTOR, SPARSE_VECTOR, ensure_collection

# Fixed namespace so the same chunk_id always gives the same point id, on any machine.
_ID_NAMESPACE = uuid.UUID("8b6f2c1e-5d0a-4f7e-9c3b-2a1d0e9f8c7b")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


@dataclass
class IndexStats:
    upserted: int
    deleted_stale: int
    total: int


def _existing_ids(client: QdrantClient, collection: str) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=False, with_vectors=False
        )
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


def index_chunks(
    client: QdrantClient,
    embedder: Embedder,
    chunks: list[Chunk],
    collection: str,
    *,
    batch_size: int = 32,
    recreate: bool = False,
) -> IndexStats:
    ids = [point_id(c.chunk_id) for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk_id in input")

    ensure_collection(client, collection, embedder.dense_size, recreate=recreate)
    stale = _existing_ids(client, collection) - set(ids)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        dense, sparse = embedder.embed_documents([c.text for c in batch])
        client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=pid,
                    vector={
                        DENSE_VECTOR: d,
                        SPARSE_VECTOR: models.SparseVector(indices=s.indices, values=s.values),
                    },
                    payload=c.payload(),
                )
                for pid, c, d, s in zip(
                    ids[start : start + batch_size], batch, dense, sparse, strict=True
                )
            ],
            wait=True,
        )

    if stale:
        client.delete(collection, points_selector=models.PointIdsList(points=list(stale)))

    return IndexStats(
        upserted=len(chunks), deleted_stale=len(stale), total=client.count(collection).count
    )
