"""Stage 4: STORE + retrieve (the Qdrant adapter).

Everything that touches Qdrant lives here -- both sides of the pipeline use it:

    * index time  (ingestion): `upsert_chunks` writes vectors + their source text.
    * query time  (retrieval): `search` finds the nearest vectors to a query.

Both share one client and one collection, which is why this is a single module
rather than being split across the ingestion and retrieval packages.

What we store alongside each vector (the "payload") is the whole reason Day 3's
citations work: a vector alone is just 768 numbers, so we attach the original
chunk `text` (to feed the LLM) plus `source` and `chunk_index` (to cite where an
answer came from). Retrieval hands those back with every hit.

Config (env, all optional):
    QDRANT_URL         default http://localhost:6333  (the docker-compose service)
    QDRANT_PATH        if set, use qdrant-client's EMBEDDED mode at this path
                       instead of a server -- no Docker needed. Same API, but a
                       single process holds the on-disk lock, so it's a dev-only
                       convenience; the real deployment uses the server (URL).
    QDRANT_COLLECTION  default astro_rag
"""

import os
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

# 768-dim, Cosine: this MUST match text-embedding-005's output (see the embedder
# and docs/day2-embeddings.md sec. 3-4). The model returns unit-normalized
# vectors, and Cosine is what it was built for -- the wrong metric here silently
# degrades retrieval, so it's a real decision, not a formality.
_VECTOR_SIZE = 768
_DISTANCE = models.Distance.COSINE

_DEFAULT_URL = "http://localhost:6333"
_DEFAULT_COLLECTION = "astro_rag"

# Stable namespace so a given (source, chunk_index) always maps to the SAME
# point id. Re-ingesting a document then overwrites its points instead of
# creating duplicates -- ingestion is idempotent.
_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

# One client, created lazily on first use (importing this module needs no
# running Qdrant -- handy for tooling/tests that never hit the store).
_client: QdrantClient | None = None


@dataclass
class SearchHit:
    """One retrieval result: the chunk text plus where it came from and how close."""

    text: str
    source: str
    chunk_index: int
    score: float


def _collection_name() -> str:
    return os.environ.get("QDRANT_COLLECTION", _DEFAULT_COLLECTION)


def _get_client() -> QdrantClient:
    """Return a cached Qdrant client -- embedded (QDRANT_PATH) or server (URL)."""
    global _client
    if _client is None:
        path = os.environ.get("QDRANT_PATH")
        if path:
            _client = QdrantClient(path=path)
        else:
            _client = QdrantClient(url=os.environ.get("QDRANT_URL", _DEFAULT_URL))
    return _client


def ensure_collection() -> None:
    """Create the collection if it doesn't exist yet (idempotent).

    Safe to call on every ingest -- it only creates on first run, so the app
    doesn't need a separate "set up the DB" step.
    """
    client = _get_client()
    name = _collection_name()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=_VECTOR_SIZE, distance=_DISTANCE),
        )


def delete_by_source(source: str) -> None:
    """Remove every point that came from `source`.

    Called before re-ingesting a document so a shorter re-chunk can't leave
    orphaned points from a previous, longer run.
    """
    client = _get_client()
    client.delete(
        collection_name=_collection_name(),
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            )
        ),
    )


def upsert_chunks(chunks: list[str], vectors: list[list[float]], source: str) -> int:
    """Write `chunks` and their `vectors` to Qdrant, tagged with `source`.

    Args:
        chunks: chunk texts (Stage 2 output).
        vectors: one vector per chunk, same order (Stage 3 output).
        source: where these chunks came from (e.g. the filename) -- used for
            citations and for `delete_by_source`.

    Returns:
        The number of points written.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"chunks/vectors length mismatch: {len(chunks)} vs {len(vectors)}")
    if not chunks:
        return 0

    points = [
        models.PointStruct(
            # Deterministic id -> re-ingesting overwrites the same point.
            id=str(uuid.uuid5(_ID_NAMESPACE, f"{source}:{i}")),
            vector=vector,
            payload={"text": chunk, "source": source, "chunk_index": i},
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    _get_client().upsert(collection_name=_collection_name(), points=points)
    return len(points)


def search(query_vector: list[float], top_k: int = 5) -> list[SearchHit]:
    """Return the `top_k` chunks whose vectors are closest to `query_vector`.

    The query vector must come from the SAME model as the stored vectors, but
    embedded with task_type RETRIEVAL_QUERY (see the embedder) -- that asymmetry
    is what makes short questions match long passages well.
    """
    response = _get_client().query_points(
        collection_name=_collection_name(),
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    hits: list[SearchHit] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            SearchHit(
                text=payload.get("text", ""),
                source=payload.get("source", "unknown"),
                chunk_index=payload.get("chunk_index", -1),
                score=point.score,
            )
        )
    return hits
