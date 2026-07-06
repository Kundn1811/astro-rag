"""Ingestion orchestrator: run one document through all four ingest stages.

    LOAD (Stage 1) -> CHUNK (Stage 2) -> EMBED (Stage 3) -> STORE (Stage 4)

This is the "write" half of RAG: hand it a file on disk and it leaves that
document searchable in Qdrant. The "read" half (query -> retrieve -> generate)
is Day 3's /query path.
"""

from pathlib import Path

import sparse_encoder
import vectorstore
from ingestion.chunker import chunk_text
from ingestion.embedder import embed_documents
from ingestion.loader import load_document


def index_document(
    path: str | Path, chunk_size: int = 500, chunk_overlap: int = 50
) -> dict:
    """Load, chunk, embed, and store one document. Returns a small summary.

    `source` is the bare filename -- it's what citations show at query time, and
    what `delete_by_source` keys on to make re-ingesting idempotent.

    Ordering matters: we EMBED before touching the store, so a failed embed
    (e.g. missing credentials) can't wipe an already-indexed version of the doc.
    Only once we have vectors do we delete the old points and write the new ones.
    """
    path = Path(path)
    source = path.name

    text = load_document(path)                                # Stage 1: LOAD
    chunks = chunk_text(text, chunk_size, chunk_overlap)      # Stage 2: CHUNK
    if not chunks:
        return {"source": source, "chunks": 0, "note": "no extractable text"}

    dense_vectors = embed_documents(chunks)                   # Stage 3a: dense EMBED
    sparse_vectors = [sparse_encoder.encode(c) for c in chunks]  # Stage 3b: sparse

    vectorstore.ensure_collection()                           # Stage 4: STORE
    vectorstore.delete_by_source(source)  # clear a prior version, if any
    written = vectorstore.upsert_chunks(chunks, dense_vectors, sparse_vectors, source)

    return {"source": source, "chunks": len(chunks), "written": written}
