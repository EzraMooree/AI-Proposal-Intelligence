"""PDF / text extraction with page tracking, and chunking for retrieval."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .config import CHUNK_CHARS, CHUNK_OVERLAP


@dataclass
class Page:
    number: int  # 1-based
    text: str


@dataclass
class Document:
    name: str
    role: str  # "rfp" | "response" | "kb"
    pages: list[Page] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def tagged_text(self) -> str:
        """Full text with explicit page markers so the model can cite pages."""
        parts = [f'<document name="{self.name}" role="{self.role}">']
        for p in self.pages:
            parts.append(f'<page number="{p.number}">\n{p.text.strip()}\n</page>')
        parts.append("</document>")
        return "\n".join(parts)


@dataclass
class Chunk:
    doc_name: str
    role: str
    page: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_name}::p{self.page}::{abs(hash(self.text)) % 10**10}"


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")  # ligatures, soft hyphens
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(data: bytes | str | Path, name: str, role: str) -> Document:
    """Extract text page by page. `data` may be raw bytes (Streamlit upload) or a path."""
    if isinstance(data, (str, Path)):
        pdf = pymupdf.open(str(data))
    else:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    doc = Document(name=name, role=role)
    with pdf:
        for i, page in enumerate(pdf, start=1):
            doc.pages.append(Page(number=i, text=_clean(page.get_text("text", sort=True))))
    if not any(p.text for p in doc.pages):
        raise ValueError(
            f"{name}: no extractable text. It may be a scanned PDF; run OCR first (e.g. ocrmypdf)."
        )
    return doc


def load_text(text: str, name: str, role: str, chars_per_page: int = 3000) -> Document:
    """Treat plain text / markdown as a document, splitting into pseudo-pages."""
    doc = Document(name=name, role=role)
    text = _clean(text)
    for i in range(0, max(len(text), 1), chars_per_page):
        doc.pages.append(Page(number=i // chars_per_page + 1, text=text[i : i + chars_per_page]))
    return doc


def load_any(data: bytes, name: str, role: str) -> Document:
    if name.lower().endswith(".pdf"):
        return load_pdf(data, name, role)
    return load_text(data.decode("utf-8", errors="replace"), name, role)


def chunk_document(doc: Document, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Split each page into overlapping chunks on paragraph boundaries; chunks never cross pages,
    so every retrieved chunk carries an exact page citation."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        paras = [p.strip() for p in re.split(r"\n\s*\n", page.text) if p.strip()]
        buf = ""
        for para in paras:
            if len(buf) + len(para) + 1 <= size:
                buf = f"{buf}\n{para}" if buf else para
                continue
            if buf:
                chunks.append(Chunk(doc.name, doc.role, page.number, buf))
                tail = buf[-overlap:] if overlap else ""
                buf = f"{tail}\n{para}" if tail else para
            else:
                buf = para
            while len(buf) > size:
                chunks.append(Chunk(doc.name, doc.role, page.number, buf[:size]))
                buf = buf[size - overlap :]
        if buf.strip():
            chunks.append(Chunk(doc.name, doc.role, page.number, buf))
    return chunks
