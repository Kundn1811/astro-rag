"""Stage 1 of ingestion: LOAD.

Take a raw file path (.pdf or .txt) and return its plain text.

Why this stage matters:
    A .txt file is already text. A PDF is a *layout* format that describes
    where to draw glyphs on a page, so extracting text means reconstructing
    reading order. Whatever text we produce here is what the chunker splits
    and the retriever searches -- garbage in, garbage out.
"""

from pathlib import Path

from pypdf import PdfReader


def load_document(path: str | Path) -> str:
    """Read a file and return its text content.

    Supported: .txt, .pdf

    Raises:
        FileNotFoundError: if `path` does not exist.
        ValueError: if the file extension is not supported.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _load_txt(path)
    if suffix == ".pdf":
        return _load_pdf(path)

    raise ValueError(f"Unsupported file type: {suffix!r} (supported: .txt, .pdf)")


def _load_txt(path: Path) -> str:
    """Read a plain-text file as UTF-8."""
    return path.read_text(encoding="utf-8")


def _load_pdf(path: Path) -> str:
    """Extract text from a PDF, one page at a time, joined by blank lines."""
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
