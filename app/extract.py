"""Yüklenen belgelerden (PDF, DOCX, TXT) düz metin çıkarır."""

from __future__ import annotations

import io
import re
import statistics
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in (".txt", ".md"):
        return _decode(data)
    if ext == ".pdf":
        return _from_pdf(data)
    if ext == ".docx":
        return _from_docx(data)
    raise ValueError(f"Desteklenmeyen dosya türü: {ext or 'uzantısız'}. PDF, DOCX veya TXT yükleyebilirsin.")


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _from_docx(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _from_pdf(data: bytes) -> str:
    import pdfplumber

    paragraphs: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            paragraphs.extend(_rebuild_paragraphs(text.splitlines()))
    if not paragraphs:
        raise ValueError("PDF'ten metin çıkarılamadı. Taranmış (resim) bir PDF olabilir.")
    return "\n\n".join(paragraphs)


def _rebuild_paragraphs(lines: list[str]) -> list[str]:
    """PDF satırlarını paragraflara geri birleştirir.
    Normal uzunluktan belirgin kısa olan ve noktalama ile biten satır, paragraf sonu kabul edilir."""
    lines = [l.strip() for l in lines]
    lengths = [len(l) for l in lines if l]
    if not lengths:
        return []
    typical = statistics.median(lengths)

    paragraphs, current = [], ""
    for line in lines:
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue
        if current.endswith("-") and re.match(r"[a-zçğıöşü]", line):
            current = current[:-1] + line  # satır sonu tirelemesini kaldır
        else:
            current = f"{current} {line}".strip()
        if len(line) < 0.75 * typical and re.search(r"[.!?:…\"”)]$", line):
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return paragraphs
