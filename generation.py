"""Stage 7: GENERATE -- the "G" in RAG.

Take the user's question plus the chunks retrieval found, and ask Gemini to
write an answer GROUNDED in those chunks, citing which passage each claim came
from.

Why grounding + citations matter (the interview point): an LLM on its own
answers confidently from memory and hallucinates. By instructing it to use ONLY
the retrieved passages and to cite them by number, we cut hallucination AND make
every answer auditable back to a source. Two harder pieces are deliberately
Day 4, not here:
    * the "refuse unless something is relevant enough" guard (a similarity-score
      threshold before we even call the LLM), and
    * reranking the retrieved passages (Stage 6).
Today is prompt-level grounding: use only the context, and say so when the
answer isn't in it.

Model: gemini-2.5-flash by default (fast + cheap, plenty for grounded QA);
override with GEMINI_MODEL.
"""

import os

from google.genai import types

from vectorstore import SearchHit
from vertex import get_client

_DEFAULT_MODEL = "gemini-2.5-flash"

# Low temperature: we want faithful extraction from the context, not creative
# writing. A high temperature here would invite the model to embellish.
_TEMPERATURE = 0.2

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


def generate_answer(question: str, hits: list[SearchHit]) -> dict:
    """Generate a grounded answer to `question` from retrieved `hits`.

    Returns {"answer": str, "sources": [...]} where each source mirrors a
    numbered passage ([1], [2], ...) so the caller can render citations.
    """
    sources = [
        {
            "n": i,
            "source": hit.source,
            "chunk_index": hit.chunk_index,
            "score": hit.score,
        }
        for i, hit in enumerate(hits, start=1)
    ]

    # Nothing retrieved (e.g. empty corpus): don't spend an LLM call just to let
    # it hallucinate with no context. The real relevance-threshold guard is Day 4.
    if not hits:
        return {
            "answer": "I couldn't find anything relevant in the indexed documents.",
            "sources": [],
        }

    context = _build_context(hits)
    prompt = f"Context passages:\n\n{context}\n\nQuestion: {question}"

    client = get_client()
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", _DEFAULT_MODEL),
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=_TEMPERATURE,
        ),
    )
    return {"answer": (response.text or "").strip(), "sources": sources}
