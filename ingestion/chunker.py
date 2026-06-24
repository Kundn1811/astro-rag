"""Stage 2 of ingestion: CHUNK.

Split a long string of text into smaller, overlapping chunks
using recursive character splitting (~500 tokens, 50 overlap).
We fill this in together after the discussion.
"""


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split `text` into overlapping chunks.

    Args:
        text: the full document text.
        chunk_size: target chunk size (we'll decide tokens vs chars in the discussion).
        chunk_overlap: how much each chunk repeats from the previous one.
    """
    # TODO (Day 1): implement recursive character splitting
    raise NotImplementedError("We'll implement this together next.")
