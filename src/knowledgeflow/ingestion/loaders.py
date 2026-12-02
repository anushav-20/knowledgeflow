"""Document ingestion: PDF, DOCX, TXT and Markdown into section-aware ``Document`` objects.

Every loader returns sections (heading + text + page) rather than one blob of text, so that
chunking can respect document structure and citations can point to a section and page.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from pathlib import Path

from ..schemas import Document, Section
from ..textutils import normalize_ws

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")

_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-Z][^.!?]{1,80}$")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


class UnsupportedFileType(ValueError):
    """Raised when a file extension is not one of the supported formats."""


def _is_heading_line(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90:
        return False
    if _NUMBERED_HEADING.match(line):
        return True
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters) and not line.endswith(".")


def _clean_heading(line: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", line.strip()).strip()


def _smart_title(line: str) -> str:
    """Title-case an ALL CAPS line but keep identifiers such as ``POL-HR-021`` intact."""
    words = []
    for word in line.split():
        words.append(word if any(c.isdigit() for c in word) or "-" in word else word.capitalize())
    return " ".join(words)


def _sections_from_lines(
    lines: Iterable[tuple[str, int | None]], first_line_title: bool = False
) -> tuple[str, list[Section]]:
    """Group ``(line, page)`` pairs into sections using the heading heuristics. Returns ``(title, sections)``.

    With ``first_line_title`` a short first line is taken as the document title (PDFs have no Title style).
    """
    title = ""
    heading = ""
    page: int | None = None
    buffer: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        text = normalize_ws(" ".join(buffer))
        if text:
            sections.append(Section(heading=heading, text=text, page=page))
        buffer.clear()

    for line, line_page in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if (
            first_line_title
            and not title
            and not sections
            and not buffer
            and len(stripped) <= 100
            and not stripped.endswith(".")
        ):
            title = stripped
            page = line_page
            continue
        if line_page != page and buffer:
            # A section that continues on a new page is split so every section has one page number.
            flush()
        if _is_heading_line(stripped):
            flush()
            if not title and not _NUMBERED_HEADING.match(stripped):
                title = _smart_title(stripped)
                heading = ""
            else:
                heading = _clean_heading(stripped)
            page = line_page
            continue
        if not buffer:
            page = line_page
        buffer.append(stripped)
    flush()
    return title, sections


def _load_txt(name: str, data: bytes) -> tuple[str, list[Section]]:
    text = data.decode("utf-8", errors="replace")
    return _sections_from_lines((line, None) for line in text.splitlines())


def _load_md(name: str, data: bytes) -> tuple[str, list[Section]]:
    text = data.decode("utf-8", errors="replace")
    title = ""
    heading = ""
    buffer: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        body = normalize_ws(" ".join(buffer))
        if body:
            sections.append(Section(heading=heading, text=body))
        buffer.clear()

    for line in text.splitlines():
        match = _MD_HEADING.match(line)
        if match:
            flush()
            level, value = len(match.group(1)), match.group(2).strip()
            if level == 1 and not title:
                title, heading = value, ""
            else:
                heading = value
        else:
            buffer.append(line)
    flush()
    return title, sections


def _load_docx(name: str, data: bytes) -> tuple[str, list[Section]]:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(data))
    title = ""
    heading = ""
    buffer: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        body = normalize_ws(" ".join(buffer))
        if body:
            sections.append(Section(heading=heading, text=body))
        buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style is not None else "") or ""
        if style == "Title":
            title = text
        elif style.startswith("Heading"):
            flush()
            heading = text
        else:
            buffer.append(text)
    flush()
    # Tables: flatten rows into a section so tabular facts are searchable.
    for t_index, table in enumerate(doc.tables, start=1):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        body = normalize_ws(" ; ".join(r for r in rows if r.strip(" |")))
        if body:
            sections.append(Section(heading=f"Table {t_index}", text=body))
    return title, sections


def _load_pdf(name: str, data: bytes) -> tuple[str, list[Section]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    lines: list[tuple[str, int | None]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        lines.extend((line, page_number) for line in text.splitlines())
    title = ""
    meta_title = getattr(reader.metadata, "title", None) if reader.metadata else None
    parsed_title, sections = _sections_from_lines(lines, first_line_title=True)
    title = parsed_title or (meta_title or "")
    return title, sections


_LOADERS = {".txt": _load_txt, ".md": _load_md, ".docx": _load_docx, ".pdf": _load_pdf}


def load_bytes(filename: str, data: bytes) -> Document:
    """Parse an uploaded file into a ``Document``. The id is a content hash, so re-uploads are idempotent."""
    suffix = Path(filename).suffix.lower()
    if suffix not in _LOADERS:
        raise UnsupportedFileType(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    title, sections = _LOADERS[suffix](filename, data)
    if not sections:
        raise ValueError(f"No extractable text found in '{filename}'")
    stem_name = Path(filename).stem
    return Document(
        doc_id=Document.make_id(data),
        name=Path(filename).name,
        source_type=suffix.lstrip("."),
        sections=sections,
        title=title or stem_name.replace("_", " ").title(),
    )


def load_path(path: str | Path) -> Document:
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file below ``directory`` (sorted, so runs are reproducible)."""
    docs = []
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_path(path))
    return docs
