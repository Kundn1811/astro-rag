"""Stage 3 of ingestion: EMBED.

Turn chunks (plain text) into vectors (lists of floats) with Gemini's
gemini-embedding-001, served via **Vertex AI**. These vectors are what Qdrant
stores and what similarity search compares -- the "why" behind every choice
here lives in docs/day2-embeddings.md.

Auth: Vertex AI uses Application Default Credentials. Point the env var
GOOGLE_APPLICATION_CREDENTIALS at your service-account JSON and the SDK picks
it up; project is read from that JSON unless GOOGLE_CLOUD_PROJECT overrides it.

Decisions that bite in production if you get them wrong:
    * task_type=RETRIEVAL_DOCUMENT for corpus chunks (queries use a *different*
      task_type at search time, but the SAME model).
    * gemini-embedding-001 only returns unit-length vectors at its full 3072
      dims; at any reduced dim the output is NOT normalized -- so we normalize
      ourselves, keeping Qdrant's cosine metric correct no matter what.
    * The model accepts ONE input per request, so this is one call per chunk.
"""

import json
import math
import os

from google import genai
from google.genai import types

# Same model MUST be used for documents (here) and queries (later) -- vectors
# from two models live in incompatible spaces.
_MODEL = "gemini-embedding-001"
_TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"

# gemini-embedding-001 defaults to 3072 dims but supports Matryoshka truncation
# to 1536 or 768. We pick 768: smaller/cheaper to store, plenty for this corpus.
# Whatever we pick here is the vector size the Qdrant collection must use.
_OUTPUT_DIM = 768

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

    A no-op on vectors that are already unit length, so it's always safe to run.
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
        One `_OUTPUT_DIM`-float, unit-normalized vector per input chunk, in the
        same order. An empty input yields an empty list (no API call).
    """
    if not chunks:
        return []

    client = _get_client()
    config = types.EmbedContentConfig(
        task_type=_TASK_TYPE_DOCUMENT,
        output_dimensionality=_OUTPUT_DIM,
    )

    # gemini-embedding-001 accepts one input per request, so we issue one call
    # per chunk. Fine for a small corpus; a large one would fire these
    # concurrently (async) instead -- a later optimization, not a Day-2 concern.
    vectors: list[list[float]] = []
    for chunk in chunks:
        response = client.models.embed_content(
            model=_MODEL,
            contents=chunk,
            config=config,
        )
        vectors.append(_normalize(response.embeddings[0].values))

    return vectors
