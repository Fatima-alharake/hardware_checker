from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from openpyxl import Workbook

from src.parsers import parse_bytes, parse_file, parse_uploaded_file


def test_parse_txt_bytes() -> None:
    doc = parse_bytes(b"Max power draw <= 12W\n", "notes.txt")
    assert doc.title == "notes.txt"
    assert doc.doc_type == "TXT"
    assert doc.content == "Max power draw <= 12W"


def test_parse_csv_bytes_attaches_headers() -> None:
    raw = b"ID,Subsystem,Requirement\nREQ-01,Thermal,Max surface temp 65C\n\nREQ-02,Power,<= 12W\n"
    doc = parse_bytes(raw, "requirements.csv")
    assert doc.doc_type == "CSV"
    assert "ID: REQ-01 | Subsystem: Thermal | Requirement: Max surface temp 65C" in doc.content
    assert "ID: REQ-02 | Subsystem: Power | Requirement: <= 12W" in doc.content


def test_parse_xlsx_bytes() -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Power"
    ws.append(["ID", "Metric", "Limit"])
    ws.append(["REQ-01", "Input Power", "12W"])
    buf = io.BytesIO()
    wb.save(buf)

    doc = parse_bytes(buf.getvalue(), "bom.xlsx")
    assert doc.doc_type == "XLSX"
    assert "ID: REQ-01 | Metric: Input Power | Limit: 12W" in doc.content


def test_parse_docx_bytes_reads_paragraphs_and_tables() -> None:
    word = Document()
    word.add_paragraph("Baseline Enclosure Spec")
    table = word.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Parameter"
    table.rows[0].cells[1].text = "Target"
    table.rows[1].cells[0].text = "Weight"
    table.rows[1].cells[1].text = "< 450g"

    buf = io.BytesIO()
    word.save(buf)

    doc = parse_bytes(buf.getvalue(), "enclosure.docx")
    assert doc.doc_type == "DOCX"
    assert "Baseline Enclosure Spec" in doc.content
    assert "Parameter: Weight | Target: < 450g" in doc.content


def test_parse_xml_bytes_generic() -> None:
    xml = b"<spec><item>Operate from -20C to 65C</item><owner>Thermal</owner></spec>"
    doc = parse_bytes(xml, "spec.xml")
    assert doc.doc_type == "XML"
    assert "[item] Operate from -20C to 65C" in doc.content
    assert "[owner] Thermal" in doc.content


def test_parse_file_and_uploaded_file(tmp_path: Path) -> None:
    file_path = tmp_path / "change_request.txt"
    file_path.write_text("Add IP67 sealing", encoding="utf-8")

    from_disk = parse_file(file_path)
    assert from_disk.title == "change_request.txt"
    assert from_disk.content == "Add IP67 sealing"

    from_stream = parse_uploaded_file(io.BytesIO(b"Add IP67 sealing"), "upload")
    assert from_stream.doc_type == "Document"
    assert from_stream.content == "Add IP67 sealing"