from pathlib import Path

import docx
import openpyxl

from app.ingestion.parser import (
    PARSERS,
    _should_ocr_pdf_page,
    parse_docx,
    parse_file,
    parse_xlsx,
)


def test_parse_file_returns_none_for_unsupported_extension(tmp_path):
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("peu importe", encoding="utf-8")

    assert parse_file(unsupported) is None


def test_parsers_registered_for_all_expected_extensions():
    assert set(PARSERS.keys()) == {".pdf", ".docx", ".xlsx", ".png", ".jpg", ".jpeg"}


def test_visual_pdf_page_is_sent_to_ocr_even_when_it_has_text():
    text = "INSTITUTIONAL ORGANIZATION CHART\nBoard of Directors"

    assert _should_ocr_pdf_page(text) is True


def test_normal_pdf_page_with_sufficient_text_does_not_force_ocr():
    text = "A regular report paragraph. " * 10

    assert _should_ocr_pdf_page(text) is False


def test_corrupted_pdf_text_is_sent_to_ocr():
    text = "H/)8/#,1,$)\"&U&=*&,.%%./)&I!.&)/!%&*&1\"1&+/)(1$"

    assert _should_ocr_pdf_page(text) is True


def test_parse_docx_extracts_paragraph_text(tmp_path):
    path = tmp_path / "note.docx"
    document = docx.Document()
    document.add_paragraph("Première phrase.")
    document.add_paragraph("")  # paragraphe vide, ne doit pas polluer le texte
    document.add_paragraph("Deuxième phrase.")
    document.save(path)

    parsed = parse_docx(path)

    assert parsed.document_name == "note.docx"
    assert len(parsed.pages) == 1
    assert "Première phrase." in parsed.pages[0].text
    assert "Deuxième phrase." in parsed.pages[0].text
    assert parsed.pages[0].page is None


def test_parse_xlsx_produces_one_page_per_sheet(tmp_path):
    path = tmp_path / "data.xlsx"
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Ventes"
    ws1.append(["Produit", "Montant"])
    ws1.append(["A", 100])
    ws2 = wb.create_sheet("Clients")
    ws2.append(["Nom"])
    ws2.append(["Ahmed"])
    wb.save(path)

    parsed = parse_xlsx(path)

    assert len(parsed.pages) == 2
    assert "Ventes" in parsed.pages[0].text
    assert "Clients" in parsed.pages[1].text


def test_full_text_joins_all_pages(tmp_path):
    path = tmp_path / "note.docx"
    document = docx.Document()
    document.add_paragraph("Ligne A")
    document.save(path)

    parsed = parse_docx(path)

    assert parsed.full_text == "Ligne A"
    assert parsed.ocr_pages_count == 0
