"""FastAPI entrypoint for astro-rag.

Endpoints:
    GET  /         liveness banner
    GET  /health   health check
    POST /ingest   index a document from data/raw/ into the vector store
    POST /query    answer a question from the corpus (retrieve + generate)
"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load .env BEFORE importing anything that reads credentials at call time, so
# GOOGLE_APPLICATION_CREDENTIALS / QDRANT_* are in os.environ for the whole app.
load_dotenv()

import vectorstore  # noqa: E402  (imports below must follow load_dotenv)
from generation import generate_answer  # noqa: E402
from ingestion.embedder import embed_query  # noqa: E402
from ingestion.pipeline import index_document  # noqa: E402

app = FastAPI(title="astro-rag", version="0.1.0")

# Documents live here; the /ingest endpoint only ever reads from this folder.
_DATA_DIR = (Path(__file__).parent / "data" / "raw").resolve()


@app.get("/")
async def root():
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


@app.post("/query")
def query(req: QueryRequest):
    """Answer `question` from the corpus: embed query -> search -> generate.

    Sync `def` for the same reason as /ingest: the embed and generate calls are
    blocking network I/O, so FastAPI runs this in a threadpool.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:
        # ensure_collection makes /query safe even before anything is ingested
        # (empty collection -> zero hits -> a graceful "nothing found" answer).
        vectorstore.ensure_collection()
        query_vector = embed_query(req.question)             # embed the question
        hits = vectorstore.search(query_vector, req.top_k)   # similarity search
        result = generate_answer(req.question, hits)         # grounded generation
    except RuntimeError as exc:  # e.g. missing Vertex AI credentials
        raise HTTPException(status_code=500, detail=str(exc))

    return {"question": req.question, **result}


# Lets `python main.py` work too, but the canonical way is:
#   uvicorn main:app --reload
# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
