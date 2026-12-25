"""Multi-format document parsers for PDF, DOCX, XLSX, CSV, XML, and TXT files."""

from __future__ import annotations

import csv
import datetime as dt
import io
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO


@dataclass
class ParsedDocument:
    """Normalized plain-text representation of an ingested document."""

    title: str
    doc_type: str
    date: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


def _format_table_rows(rows: list[list[str]]) -> list[str]:
    """Format tabular rows using the first non-empty row as column headers."""
    cleaned = [[c.strip() for c in row] for row in rows if any(c.strip() for c in row)]
    if not cleaned:
        return []
    if len(cleaned) == 1:
        return [" | ".join(c for c in cleaned[0] if c)]

    headers = cleaned[0]
    lines: list[str] = []
    for row in cleaned[1:]:
        pairs = [
            f"{headers[i]}: {val}" if i < len(headers) and headers[i] else val
            for i, val in enumerate(row)
            if val
        ]
        if pairs:
            lines.append(" | ".join(pairs))
    return lines


def parse_pdf_bytes(data: bytes) -> str:
    """Extract text and structured tables from PDF bytes using pdfplumber."""
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(text)
            for table in page.extract_tables() or []:
                rows = [["" if cell is None else str(cell) for cell in row] for row in table]
                formatted = _format_table_rows(rows)
                if formatted:
                    parts.append("\n".join(formatted))
    return "\n\n".join(parts).strip()


def parse_docx_bytes(data: bytes) -> str:
    """Extract paragraphs and structured tables from DOCX bytes."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        parts.extend(_format_table_rows(rows))
    return "\n".join(parts).strip()


def parse_csv_bytes(data: bytes) -> str:
    """Extract header-labeled rows from CSV bytes."""
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    return "\n".join(_format_table_rows(list(reader))).strip()


def parse_xlsx_bytes(data: bytes) -> str:
    """Extract header-labeled rows from each sheet of an Excel (.xlsx) workbook."""
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        sections: list[str] = []
        multi_sheet = len(wb.sheetnames) > 1
        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            rows = [
                ["" if cell is None else str(cell) for cell in row]
                for row in sheet.iter_rows(values_only=True)
            ]
            formatted = _format_table_rows(rows)
            if not formatted:
                continue
            if multi_sheet:
                sections.append(f"[Sheet: {sheet_name}]")
            sections.extend(formatted)
        return "\n".join(sections).strip()
    finally:
        wb.close()


def parse_xml_bytes(data: bytes) -> str:
    """Extract readable text from any XML document."""
    text = data.decode("utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return text.strip()

    lines: list[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        elem_text = (elem.text or "").strip()
        if elem_text:
            lines.append(f"[{tag}] {elem_text}")
    return "\n".join(lines).strip() if lines else text.strip()


def parse_bytes(
    data: bytes,
    filename: str,
    default_date: str | None = None,
) -> ParsedDocument:
    """Parse raw file bytes into a ParsedDocument based on file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        content = parse_pdf_bytes(data)
    elif suffix == ".docx":
        content = parse_docx_bytes(data)
    elif suffix == ".xlsx":
        content = parse_xlsx_bytes(data)
    elif suffix == ".csv":
        content = parse_csv_bytes(data)
    elif suffix == ".xml":
        content = parse_xml_bytes(data)
    else:
        content = data.decode("utf-8", errors="replace").strip()

    return ParsedDocument(
        title=filename,
        doc_type=suffix.lstrip(".").upper() or "Document",
        date=default_date or dt.date.today().isoformat(),
        content=content,
        metadata={"extension": suffix or ".txt"},
    )


def parse_file(file_path: str | Path) -> ParsedDocument:
    """Parse a local file into a ParsedDocument."""
    path = Path(file_path)
    mtime = dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
    return parse_bytes(path.read_bytes(), path.name, default_date=mtime)


def parse_uploaded_file(uploaded_file: BinaryIO, filename: str) -> ParsedDocument:
    """Parse a file-like object (e.g., Streamlit UploadedFile)."""
    return parse_bytes(uploaded_file.read(), filename)