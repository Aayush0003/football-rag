"""Build the rules chunks and write them into Qdrant (the collection from settings).

Usage:  uv run python -m scripts.build_index [--recreate]
  --recreate  drop and rebuild the collection (needed after changing the embedding model)
"""

import argparse
import time

from app.config import get_settings
from app.retrieval.embeddings import FastEmbedder
from app.retrieval.indexer import index_chunks
from app.retrieval.qdrant_store import get_client
from scripts.build_chunks import build_rules_chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    t0 = time.perf_counter()
    chunks = build_rules_chunks()
    print(f"Chunks: {len(chunks)}  ({time.perf_counter() - t0:.1f}s)")

    t1 = time.perf_counter()
    embedder = FastEmbedder(settings)
    print(
        f"Models loaded: {settings.dense_model}, {settings.sparse_model}  "
        f"({time.perf_counter() - t1:.1f}s)"
    )

    t2 = time.perf_counter()
    stats = index_chunks(
        get_client(settings), embedder, chunks, settings.qdrant_collection, recreate=args.recreate
    )
    print(
        f"Indexed into '{settings.qdrant_collection}': upserted {stats.upserted}, "
        f"removed {stats.deleted_stale} stale, total {stats.total}  "
        f"({time.perf_counter() - t2:.1f}s)"
    )


if __name__ == "__main__":
    main()
