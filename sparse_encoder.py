"""Sparse (BM25-style) encoder for hybrid search -- written from scratch.

Dense embeddings capture MEANING but are blind to exact tokens: a rare name, an
error code, an ID, or domain jargon can get semantically "averaged away." A
sparse keyword vector fixes that -- it's mostly zeros, with a weight on each term
that actually appears. Hybrid search fuses the two so neither's blind spot sinks
a result.

We emit {term_id -> term_frequency} vectors and let QDRANT do the IDF part (the
collection is created with the IDF modifier). So this encoder is STATELESS -- no
corpus "fit" step -- which matters because we ingest documents one at a time and
couldn't compute global IDF here anyway. Qdrant weights rarer terms higher at
query time using its own corpus statistics.

Term ids use the hashing trick: crc32(token) into a 32-bit space. No vocabulary
to persist, and it's deterministic across processes -- Python's built-in hash()
is per-process salted, so it can't be used for stable ids.

Simplification worth stating in an interview: this is TF x (Qdrant IDF), i.e.
TF-IDF-shaped rather than full BM25 -- we skip BM25's k1/b length normalization to
stay stateless. It's enough to catch the exact-term matches dense search misses.
"""

import re
import zlib

# Qdrant sparse indices are unsigned 32-bit ints.
_MASK32 = 0xFFFFFFFF

# Tokenizer: lowercase runs of letters/digits. Simple and language-agnostic
# enough for keyword matching; punctuation and case are dropped.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _term_id(token: str) -> int:
    """Map a token to a stable 32-bit id (hashing trick)."""
    return zlib.crc32(token.encode("utf-8")) & _MASK32


def encode(text: str) -> tuple[list[int], list[float]]:
    """Encode `text` into a sparse vector as (indices, values).

    `values` are raw term frequencies (Qdrant applies IDF at query time).
    Returns empty lists when `text` has no tokens -- callers can then skip the
    sparse branch of a hybrid query.
    """
    counts: dict[int, int] = {}
    for token in _TOKEN_RE.findall(text.lower()):
        term = _term_id(token)
        counts[term] = counts.get(term, 0) + 1

    indices = list(counts.keys())
    values = [float(counts[i]) for i in indices]
    return indices, values
