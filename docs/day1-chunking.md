# Day 1 — Ingestion: Load + Chunk (concept)

> Goal of the day: get PDFs/text in, split them into sensible chunks, and
> inspect the chunks by eye. This file is the *why* behind the code in
> `ingestion/loader.py` and `ingestion/chunker.py`.

The pipeline has two stages today:

    raw file  --(Stage 1: LOAD)-->  plain text  --(Stage 2: CHUNK)-->  chunks

Everything downstream (embed, store, retrieve, generate) only ever sees the
output of these two stages. Garbage in, garbage out — this is the foundation.

---

## STAGE 1 — LOAD

### 1. The job

Take a raw file path (`.txt` or `.pdf`) and return its plain text. Nothing
clever — but the *quality* of this text caps everything after it.

### 2. Why a PDF is harder than a .txt

A `.txt` file is already text — read it as UTF-8 and you're done.

A PDF is a **layout format**. It describes where to draw glyphs on a page, not
a clean stream of sentences. Extracting text means reconstructing reading order
from positioned characters. Real-world traps:

- multi-column layouts read across columns instead of down,
- headers/footers/page numbers get spliced into the body,
- tables collapse into word soup,
- scanned PDFs have no text layer at all (you'd need OCR).

We use `pypdf` to pull text page by page and join pages with blank lines. It's
good enough for clean, text-based PDFs (like a resume). The lesson worth
keeping: whatever mess survives extraction is what your retriever searches —
so eyeball the loaded text, not just the chunks.

---

## STAGE 2 — CHUNK

### 3. Why chunk at all

Three independent reasons, each one alone is sufficient:

1. **Embedding input limits.** An embedding model takes a bounded number of
   tokens (Gemini `text-embedding-004`: 2048). A whole document won't fit.
2. **Vector quality.** One vector must summarize the whole input. Embed an
   entire document and you get a blurry *average* of every topic in it —
   useless for precise retrieval. Smaller, focused chunks = sharper vectors.
3. **Prompt budget at generation time.** You'll later stuff retrieved chunks
   into a Gemini prompt. Small, relevant chunks let you fit several good ones
   instead of one giant mediocre one.

So chunking isn't a preprocessing chore — it's the single biggest lever on
retrieval quality. Bad chunks are the #1 cause of bad RAG.

### 4. The size trade-off (the interview question)

"Why did you pick your chunk size?" is a near-guaranteed question. The answer
is a balance with a tension in the middle:

    too SMALL                         too LARGE
    -----------------------------------------------------
    chunk lacks standalone context    vector is a blurry average
    "it" refers to... what?           of several unrelated ideas
    retrieval returns fragments       retrieval is imprecise; wastes
                                       prompt budget on irrelevant text

We start at **~500 tokens with 50 overlap** as a sensible default, then INSPECT
and adjust. Important framing: there is no universal right number — it depends
on your documents and your queries. Being able to explain the trade-off and
say "I validated by eye" beats quoting a magic number.

### 5. Why measure size in TOKENS, not characters

Tokens are the unit embedding models and LLMs actually consume. A 500-token
budget maps directly to the model's real limit; "500 characters" doesn't —
character counts drift wildly across languages and content (code, whitespace,
punctuation). We use `tiktoken` (`cl100k_base`) purely as a **yardstick** to
measure size. It's not Gemini's exact tokenizer, but it's a close, stable proxy
for *sizing* — which is all we need here.

### 6. Overlap — why chunks repeat each other's edges

A hard cut at 500 tokens can slice a sentence (or an idea) right down the
middle, leaving the key fact split across two chunks where neither alone answers
the query. **Overlap** repeats the last ~50 tokens of one chunk at the start of
the next, so a boundary-straddling idea survives intact in at least one chunk.

Cost: a little duplicated storage. Benefit: you stop losing answers at chunk
seams. Cheap insurance.

### 7. Recursive character splitting — the algorithm

We split at the most NATURAL boundary that still keeps a chunk under the limit,
falling back to finer boundaries only when needed. Separators, most natural
first:

    "\n\n"   paragraph break   (best — preserves whole ideas)
    "\n"     line break
    " "      word break
    ""       single characters  (last resort)

The recursion: try to split on paragraphs. Any resulting piece that still
exceeds the limit gets re-split on the next-finer separator (lines), and so on
down to characters if a piece is truly monolithic. Pieces that already fit get
**greedily merged** back up to ~chunk_size, with overlap added between them.

Why hand-write this instead of importing a library splitter? So every decision
is visible and explainable. (LangChain's `RecursiveCharacterTextSplitter` does
the same thing — you now know what's inside the black box.)

### 8. One subtle correctness detail worth knowing

Chunk size is measured on the **actual joined text**, not by summing each
piece's token count. Tokenizers attach leading whitespace to the *next* token,
so adding up per-piece counts OVER-estimates the total — and would produce
chunks that come out too small. Always tokenize the final joined string to
check the real size. (This is the kind of off-by-a-bit bug that quietly hurts
retrieval without ever throwing an error.)

---

## 9. Inspect, don't trust

The deliverable for Day 1 isn't "code that runs" — it's **chunks that look
sensible** on a real document (the resume PDF). Read a handful:

- Does each chunk stand on its own, or does it start mid-sentence?
- Did a section header get stranded alone, away from its content?
- Are chunks roughly the target size, or wildly uneven?

If they look wrong, tune `chunk_size` / `chunk_overlap` (or improve loading)
BEFORE moving on. Every later stage inherits these chunks.

---

## Gut-check questions

1. Give two independent reasons a 50-page document can't be embedded as one
   vector.
2. Why measure chunk size in tokens instead of characters?
3. What does overlap protect against, concretely?
