"""Stage 7: GENERATE -- the "G" in RAG.

Take the user's question plus the chunks retrieval found, and ask Gemini to
write an answer GROUNDED in those chunks, citing which passage each claim came
from.

Why grounding + citations matter (the interview point): an LLM on its own
answers confidently from memory and hallucinates. By instructing it to use ONLY
the retrieved passages and to cite them by number, we cut hallucination AND make
every answer auditable back to a source.

Two layers of hallucination control live here:
    1. RELEVANCE GUARD (Day 4) -- before spending an LLM call, refuse when even
       the best retrieved chunk isn't relevant enough. `hits` arrive already
       reranked (Stage 6, reranker.py), so hits[0].score is the ranker's
       calibrated 0..1 relevance -- a meaningful threshold, unlike raw fusion
       scores. This is what stops confident answers to out-of-domain questions.
    2. PROMPT GROUNDING -- for questions that clear the guard, instruct the model
       to answer only from the context and cite it.

Model: gemini-2.5-flash by default (fast + cheap, plenty for grounded QA);
override with GEMINI_MODEL. Threshold: RELEVANCE_THRESHOLD (default 0.3) -- a
starting point to calibrate against the Day-6 eval set.
"""

import os

from google.genai import types

from vectorstore import SearchHit
from vertex import get_client

_DEFAULT_MODEL = "gemini-2.5-flash"

# Low temperature: we want faithful extraction from the context, not creative
# writing. A high temperature here would invite the model to embellish.
_TEMPERATURE = 0.2

# Relevance guard: if the top reranked chunk scores below this, treat the
# question as out-of-domain and refuse. Calibrate against the Day-6 eval set.
_DEFAULT_THRESHOLD = 0.3

_REFUSAL = (
    "I couldn't find anything relevant enough in the indexed documents to "
    "answer that."
)


def _relevance_threshold() -> float:
    """The current relevance cutoff (env-overridable, read at call time)."""
    return float(os.environ.get("RELEVANCE_THRESHOLD", _DEFAULT_THRESHOLD))

_SYSTEM_INSTRUCTION = (
    "You are a question-answering assistant for a document corpus. "
    "Answer the user's question using ONLY the numbered context passages "
    "provided. Cite the passages you rely on inline with their number in square "
    "brackets, e.g. [1] or [2][3]. If the passages do not contain enough "
    "information to answer, say you don't know based on the provided documents. "
    "Do not use outside knowledge and do not invent sources."
)


def _build_context(hits: list[SearchHit]) -> str:
    """Render retrieved hits as a numbered context block the model can cite."""
    blocks = [f"[{i}] (source: {hit.source})\n{hit.text}" for i, hit in enumerate(hits, start=1)]
    return "\n\n".join(blocks)


def passes_guard(hits: list[SearchHit], min_score: float | None = None) -> bool:
    """True if the top reranked hit clears the relevance threshold.

    Shared by generate_answer, generate_answer_stream, AND the streaming caller
    (to decide whether to emit citations), so the refuse/answer decision is made
    in exactly one place.
    """
    if min_score is None:
        min_score = _relevance_threshold()
    return bool(hits) and hits[0].score >= min_score


def build_sources(hits: list[SearchHit]) -> list[dict]:
    """The citation list handed to the caller: one entry per numbered passage."""
    return [
        {"n": i, "source": h.source, "chunk_index": h.chunk_index, "score": h.score}
        for i, h in enumerate(hits, start=1)
    ]


def _model() -> str:
    return os.environ.get("GEMINI_MODEL", _DEFAULT_MODEL)


def _prompt(question: str, hits: list[SearchHit]) -> str:
    return f"Context passages:\n\n{_build_context(hits)}\n\nQuestion: {question}"


def _gen_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=_TEMPERATURE,
    )


def generate_answer(question: str, hits: list[SearchHit], min_score: float | None = None) -> dict:
    """Generate a grounded answer to `question` from retrieved `hits`.

    `hits` are expected to be reranked, so hits[0].score is the ranker's
    calibrated top relevance. If that is below `min_score` (default:
    RELEVANCE_THRESHOLD env) -- or there are no hits at all -- we REFUSE instead
    of calling the LLM: no relevant context means no grounded answer is possible,
    and answering anyway is exactly how a RAG system hallucinates.

    Returns {"answer": str, "sources": [...]} where each source mirrors a
    numbered passage ([1], [2], ...) so the caller can render citations. On a
    refusal, "sources" is empty.
    """
    if not passes_guard(hits, min_score):
        return {"answer": _REFUSAL, "sources": []}

    client = get_client()
    response = client.models.generate_content(
        model=_model(),
        contents=_prompt(question, hits),
        config=_gen_config(),
    )
    return {"answer": (response.text or "").strip(), "sources": build_sources(hits)}


def generate_answer_stream(question: str, hits: list[SearchHit], min_score: float | None = None):
    """Yield the grounded answer as text deltas (a generator).

    Same relevance guard as generate_answer: on a refusal it yields the single
    refusal string and stops -- no LLM call. Sources are NOT yielded here; the
    caller already has `hits` (via build_sources) and emits citations itself,
    since they're known before generation even starts.
    """
    if not passes_guard(hits, min_score):
        yield _REFUSAL
        return

    client = get_client()
    stream = client.models.generate_content_stream(
        model=_model(),
        contents=_prompt(question, hits),
        config=_gen_config(),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text
