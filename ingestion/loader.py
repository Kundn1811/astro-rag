"""Stage 1 of ingestion: LOAD.

Take a raw file path (PDF or .txt) and return its plain text.
We fill this in together after the discussion.
"""

from pathlib import Path


def load_document(path: str | Path) -> str:
    """Read a file and return its text content.

    Supported (planned): .txt, .pdf
    """
    # TODO (Day 1): implement .txt and .pdf loading
    raise NotImplementedError("We'll implement this together next.")
