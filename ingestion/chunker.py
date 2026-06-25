"""Stage 2 of ingestion: CHUNK.

Recursive character splitting, written from scratch so every decision is
visible (rather than importing a black-box splitter).

Key idea: break text at the most *natural* boundary that still keeps each
chunk under the size limit -- paragraphs first, then lines, then words, then
single characters as a last resort. Sizes are measured in TOKENS (via
tiktoken), because tokens are the unit embedding models and LLMs care about.
"""

import tiktoken

# cl100k_base is a modern tokenizer. We use it only as a *yardstick* to measure
# chunk size -- a fine proxy for sizing even though we'll generate with Gemini.
_ENCODER = tiktoken.get_encoding("cl100k_base")

# Separators from most natural (paragraph break) to least (single character).
_SEPARATORS = ["\n\n", "\n", " ", ""]


def count_tokens(text: str) -> int:
    """How many tokens `text` is, per the tiktoken yardstick."""
    return len(_ENCODER.encode(text))


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split `text` into overlapping chunks of at most ~`chunk_size` tokens.

    Args:
        text: the full document text.
        chunk_size: target maximum tokens per chunk.
        chunk_overlap: tokens each chunk repeats from the end of the previous one.

    Returns:
        A list of chunk strings, in document order. (A chunk may slightly exceed
        `chunk_size` when overlap from the previous chunk is carried in.)
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    def merge(pieces: list[str], separator: str) -> list[str]:
        """Greedily pack small `pieces` into chunks, adding overlap between them.

        This is where chunk_size and chunk_overlap are actually enforced. We
        measure size on the *actual joined text* (not by summing per-piece token
        counts) because tokenizers attach whitespace to the next token, so
        summing pieces overestimates and produces chunks that are too small.
        """
        chunks: list[str] = []
        window: list[str] = []  # pieces accumulating into the current chunk

        for piece in pieces:
            # Would adding this piece push the joined chunk over the limit?
            if window and count_tokens(separator.join(window + [piece])) > chunk_size:
                chunks.append(separator.join(window))
                # Slide the window forward, dropping from the front until the
                # remaining tail is within the overlap budget. That tail becomes
                # the start of the next chunk (the overlap).
                while window and count_tokens(separator.join(window)) > chunk_overlap:
                    window.pop(0)

            window.append(piece)

        if window:
            chunks.append(separator.join(window))
        return chunks

    def split(text: str, separators: list[str]) -> list[str]:
        """Recursively split `text`, preferring earlier (more natural) separators."""
        # 1. Choose the first separator that actually appears in this text.
        separator = separators[-1]   # fallback: "" -> split into characters
        remaining: list[str] = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                remaining = separators[i + 1:]
                break

        # 2. Split on it. "" means "split into individual characters".
        pieces = text.split(separator) if separator else list(text)

        # 3. Pieces that already fit get merged; pieces still too big recurse
        #    down to the next, finer separator.
        out: list[str] = []
        good: list[str] = []
        for piece in pieces:
            if count_tokens(piece) <= chunk_size:
                good.append(piece)
                continue
            if good:  # flush the small pieces gathered so far
                out.extend(merge(good, separator))
                good = []
            if remaining:  # break the oversized piece further
                out.extend(split(piece, remaining))
            else:  # no separators left: keep it as-is
                out.append(piece)
        if good:
            out.extend(merge(good, separator))
        return out

    chunks = split(text, _SEPARATORS)
    return [c for c in chunks if c.strip()]  # drop empty/whitespace-only chunks
