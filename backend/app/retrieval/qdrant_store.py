"""Qdrant connection and collection setup.

One collection holds two named vectors per chunk:
  - "dense": embedding from a small sentence model (meaning-based search)
  - "bm25":  sparse keyword vector (exact-word search); Qdrant applies IDF itself
Hybrid search later queries both and fuses the results with RRF inside Qdrant.
"""

from qdrant_client import QdrantClient, models

from app.config import Settings

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"

# Payload fields we filter on get an index so filtered searches stay fast.
INDEXED_PAYLOAD_FIELDS = {
    "source_type": models.PayloadSchemaType.KEYWORD,
    "chapter": models.PayloadSchemaType.KEYWORD,
    "law": models.PayloadSchemaType.INTEGER,
}


def get_client(settings: Settings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=30)


def ensure_collection(
    client: QdrantClient, name: str, dense_size: int, *, recreate: bool = False
) -> bool:
    """Create the collection if missing (or always, with recreate=True).

    Returns True if a collection was created, False if it already existed.
    """
    if client.collection_exists(name):
        if not recreate:
            return False
        client.delete_collection(name)

    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=dense_size, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            # BM25 needs IDF (how rare a word is across all chunks); Qdrant computes it.
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    for field, schema in INDEXED_PAYLOAD_FIELDS.items():
        client.create_payload_index(name, field, field_schema=schema)
    return True
