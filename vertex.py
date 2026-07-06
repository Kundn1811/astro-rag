"""Shared Vertex AI (Gemini) client.

Both sides of RAG talk to Gemini through Vertex AI and need the SAME
authenticated client: embedding (ingestion/embedder.py) and generation
(generation.py). So it's created once, here.

Auth: Vertex AI uses Application Default Credentials. Point the env var
GOOGLE_APPLICATION_CREDENTIALS at your service-account JSON and the SDK picks it
up; the project is read from that JSON unless GOOGLE_CLOUD_PROJECT overrides it.
Region defaults to us-central1 (override with GOOGLE_CLOUD_LOCATION).

The client is created lazily on first use, so importing this module (or anything
that imports it) needs no credentials -- handy for tests and tooling that never
call the API.
"""

import json
import os

from google import genai

_DEFAULT_LOCATION = "us-central1"

_client: genai.Client | None = None


def get_client() -> genai.Client:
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
