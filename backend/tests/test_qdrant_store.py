"""Collection setup tests.

The first tests use Qdrant's in-memory mode (no server needed).
The last test talks to the real Qdrant from .env and is skipped if it is not reachable.
"""

import uuid

import pytest
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.retrieval.qdrant_store import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    ensure_collection,
    get_client,
)

DIM = 4  # tiny vectors are enough to test the plumbing


@pytest.fixture
def mem_client():
    return QdrantClient(":memory:")


def _point(pid: int, dense: list[float], words: dict[int, float], source_type: str):
    return models.PointStruct(
        id=pid,
        vector={
            DENSE_VECTOR: dense,
            SPARSE_VECTOR: models.SparseVector(indices=list(words), values=list(words.values())),
        },
        payload={"source_type": source_type},
    )


def test_creates_collection_with_dense_and_sparse_vectors(mem_client):
    assert ensure_collection(mem_client, "t", DIM) is True
    params = mem_client.get_collection("t").config.params
    assert params.vectors[DENSE_VECTOR].size == DIM
    assert SPARSE_VECTOR in params.sparse_vectors


def test_second_call_keeps_existing_collection(mem_client):
    ensure_collection(mem_client, "t", DIM)
    mem_client.upsert("t", [_point(1, [1, 0, 0, 0], {7: 1.0}, "rules")])
    assert ensure_collection(mem_client, "t", DIM) is False
    assert mem_client.count("t").count == 1  # data survived


def test_recreate_wipes_data(mem_client):
    ensure_collection(mem_client, "t", DIM)
    mem_client.upsert("t", [_point(1, [1, 0, 0, 0], {7: 1.0}, "rules")])
    assert ensure_collection(mem_client, "t", DIM, recreate=True) is True
    assert mem_client.count("t").count == 0


def test_dense_and_sparse_search_both_work(mem_client):
    ensure_collection(mem_client, "t", DIM)
    mem_client.upsert(
        "t",
        [
            _point(1, [1, 0, 0, 0], {7: 1.0}, "rules"),
            _point(2, [0, 1, 0, 0], {9: 1.0}, "player"),
        ],
    )
    dense = mem_client.query_points("t", query=[0.9, 0.1, 0, 0], using=DENSE_VECTOR, limit=1)
    assert dense.points[0].id == 1

    sparse = mem_client.query_points(
        "t", query=models.SparseVector(indices=[9], values=[1.0]), using=SPARSE_VECTOR, limit=1
    )
    assert sparse.points[0].id == 2


def test_source_type_filter(mem_client):
    ensure_collection(mem_client, "t", DIM)
    mem_client.upsert(
        "t",
        [
            _point(1, [1, 0, 0, 0], {7: 1.0}, "rules"),
            _point(2, [1, 0, 0, 0], {7: 1.0}, "player"),
        ],
    )
    only_rules = models.Filter(
        must=[models.FieldCondition(key="source_type", match=models.MatchValue(value="rules"))]
    )
    res = mem_client.query_points(
        "t", query=[1, 0, 0, 0], using=DENSE_VECTOR, query_filter=only_rules, limit=10
    )
    assert [p.id for p in res.points] == [1]


@pytest.mark.integration
def test_real_qdrant_roundtrip():
    """Creates a throwaway collection on the real server, checks it, deletes it."""
    client = get_client(Settings())
    try:
        client.get_collections()
    except Exception as exc:  # noqa: BLE001 - any connection failure means "skip"
        pytest.skip(f"Qdrant not reachable: {type(exc).__name__}")

    name = f"test_{uuid.uuid4().hex[:8]}"
    try:
        assert ensure_collection(client, name, DIM) is True
        client.upsert(name, [_point(1, [1, 0, 0, 0], {7: 1.0}, "rules")], wait=True)
        assert client.count(name).count == 1
    finally:
        client.delete_collection(name)
    assert not client.collection_exists(name)
