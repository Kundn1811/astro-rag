"""Stage 3 of ingestion: EMBED.

Turn chunks (plain text) into vectors (lists of floats) with Vertex AI's
text-embedding-005. These vectors are what Qdrant stores and what similarity
search compares -- the "why" behind every choice here lives in
docs/day2-embeddings.md.

Auth: Vertex AI uses Application Default Credentials. Point the env var
GOOGLE_APPLICATION_CREDENTIALS at your service-account JSON and the SDK picks
it up; project is read from that JSON unless GOOGLE_CLOUD_PROJECT overrides it.

Decisions that bite in production if you get them wrong:
    * task_type=RETRIEVAL_DOCUMENT for corpus chunks (queries use a *different*
      task_type at search time, but the SAME model).
    * Batch the chunks: text-embedding-005 accepts many inputs per request, so
      we send them in batches instead of one call per chunk.
"""

import json
import math
import os

from google import genai
from google.genai import types

# Same model MUST be used for documents (here) and queries (later) -- vectors
# from two models live in incompatible spaces.
_MODEL = "text-embedding-005"
_TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"

# text-embedding-005 outputs 768-dim, unit-normalized vectors natively. This is
# the vector size the Qdrant collection must use.
_EMBED_DIM = 768

# Vertex caps both the number of inputs (up to 250) AND the total tokens per
# request, so we batch conservatively: ~500-token chunks * 32 stays well under
# the token ceiling.
_BATCH_SIZE = 32

# Region that serves the model; override with GOOGLE_CLOUD_LOCATION if needed.
_DEFAULT_LOCATION = "us-central1"

# One client, created lazily on first use (so importing this module needs no
# credentials -- handy for tests and tooling that never embed).
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    """Return a cached Vertex AI Gemini client."""
    global _client
    if _client is None:
        creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if not creds_path:
            raise RuntimeError(
                "GOOGLE_APPLICATION_CREDENTIALS is not set. Point it at your "
                "Vertex AI service-account JSON (in .env or the shell)."
            )
        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or _project_from_credentials(
            creds_path
        )
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", _DEFAULT_LOCATION)
        _client = genai.Client(vertexai=True, project=project, location=location)
    return _client


def _project_from_credentials(path: str) -> str:
    """Read project_id out of the service-account JSON (saves one env var)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    project = data.get("project_id")
    if not project:
        raise RuntimeError(
            "No project_id in the credentials file; set GOOGLE_CLOUD_PROJECT."
        )
    return project


def _normalize(vector: list[float]) -> list[float]:
    """L2-normalize so cosine/dot-product compare direction only.

    text-embedding-005 already returns unit-length vectors, so this is a no-op
    here -- kept as defensive insurance if the model or output dim ever changes.
    """
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


def embed_documents(chunks: list[str]) -> list[list[float]]:
    """Embed corpus `chunks` into vectors, preserving input order.

    Args:
        chunks: chunk texts from the chunker (Stage 2).

    Returns:
        One `_EMBED_DIM`-float, unit-normalized vector per input chunk, in the
        same order. An empty input yields an empty list (no API call).
    """
    if not chunks:
        return []

    client = _get_client()
    config = types.EmbedContentConfig(task_type=_TASK_TYPE_DOCUMENT)

    vectors: list[list[float]] = []
    for start in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[start : start + _BATCH_SIZE]
        response = client.models.embed_content(
            model=_MODEL,
            contents=batch,
            config=config,
        )
        # response.embeddings is one entry per input, in order.
        vectors.extend(_normalize(embedding.values) for embedding in response.embeddings)

    return vectors
