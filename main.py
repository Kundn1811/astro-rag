"""FastAPI entrypoint for astro-rag.

Endpoints:
    GET  /              chat UI (static page)
    GET  /api           liveness banner (JSON)
    GET  /health        health check
    POST /ingest        index a document from data/raw/ into the vector store
    POST /query         answer a question from the corpus (retrieve + generate)
    POST /query/stream  same, but stream the answer token-by-token (SSE)
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Load .env BEFORE importing anything that reads credentials at call time, so
# GOOGLE_APPLICATION_CREDENTIALS / QDRANT_* are in os.environ for the whole app.
load_dotenv()

import reranker  # noqa: E402  (imports below must follow load_dotenv)
import sparse_encoder  # noqa: E402
import vectorstore  # noqa: E402
from generation import (  # noqa: E402
    build_sources,
    generate_answer,
    generate_answer_stream,
    passes_guard,
)
from ingestion.embedder import embed_query  # noqa: E402
from ingestion.pipeline import index_document  # noqa: E402

# Hybrid search over-fetches this many candidates; the reranker trims to top_k.
_RERANK_CANDIDATES = 20

app = FastAPI(title="astro-rag", version="0.1.0")

# Documents live here; the /ingest endpoint only ever reads from this folder.
_DATA_DIR = (Path(__file__).parent / "data" / "raw").resolve()

# The chat UI (Day 5) is a single self-contained static page served from here.
_STATIC_DIR = (Path(__file__).parent / "static").resolve()
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/")
async def root():
    """Serve the chat UI. The old JSON banner now lives at /api."""
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/api")
async def api_banner():
    return {"message": "astro-rag is running. See /docs for the API."}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


class IngestRequest(BaseModel):
    filename: str  # a file inside data/raw/, e.g. "sample.txt"
    chunk_size: int = 500
    chunk_overlap: int = 50


@app.post("/ingest")
def ingest(req: IngestRequest):
    """Index one document from data/raw/ into Qdrant.

    Sync `def` on purpose: index_document does blocking network I/O (the embed
    call) and blocking Qdrant calls, so FastAPI runs it in a threadpool instead
    of stalling the event loop.
    """
    # Resolve safely inside data/raw/ -- reject path traversal ("../secrets").
    target = (_DATA_DIR / req.filename).resolve()
    if _DATA_DIR != target and _DATA_DIR not in target.parents:
        raise HTTPException(status_code=400, detail="filename must be inside data/raw/")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"no such file: {req.filename}")

    try:
        return index_document(target, req.chunk_size, req.chunk_overlap)
    except RuntimeError as exc:  # e.g. missing Vertex AI credentials
        raise HTTPException(status_code=500, detail=str(exc))


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5  # how many chunks to retrieve and feed the model


def _retrieve(question: str, top_k: int):
    """Shared retrieval for both query endpoints: hybrid search -> rerank.

    ensure_collection keeps this safe even before anything is ingested (an empty
    collection just yields zero hits, which the guard turns into a refusal).
    """
    vectorstore.ensure_collection()
    dense = embed_query(question)                    # meaning vector
    sparse = sparse_encoder.encode(question)         # keyword vector
    candidates = vectorstore.search(dense, sparse, _RERANK_CANDIDATES)  # hybrid (RRF)
    return reranker.rerank(question, candidates, top_k)                 # rerank -> top_k


def _sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event: an event name plus a JSON data line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/query")
def query(req: QueryRequest):
    """Answer `question` from the corpus: retrieve -> rerank -> generate.

    Sync `def` for the same reason as /ingest: the embed/rerank/generate calls
    are blocking network I/O, so FastAPI runs this in a threadpool.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:
        hits = _retrieve(req.question, req.top_k)
        result = generate_answer(req.question, hits)  # grounded generation (+ guard)
    except RuntimeError as exc:  # e.g. missing Vertex AI credentials
        raise HTTPException(status_code=500, detail=str(exc))

    return {"question": req.question, **result}


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    """Same as /query, but stream the answer token-by-token over SSE.

    Retrieval runs first (so credential/setup errors still surface as a clean
    HTTP error); only the LLM generation is streamed. Events:
        sources -> the citations (sent once, up front -- known before generating)
        token   -> one answer delta (many)
        done    -> end of stream
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:
        hits = _retrieve(req.question, req.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    # Citations are empty on a refusal, matching /query's behaviour.
    sources = build_sources(hits) if passes_guard(hits) else []

    def events():
        yield _sse("sources", {"sources": sources})
        for delta in generate_answer_stream(req.question, hits):
            yield _sse("token", {"text": delta})
        yield _sse("done", {})

    return StreamingResponse(events(), media_type="text/event-stream")


# Lets `python main.py` work too, but the canonical way is:
#   uvicorn main:app --reload
# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
