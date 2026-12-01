"""
Étape 2 de l'architecture : Document Parsing.
Convertit chaque type de fichier en texte brut + métadonnées de base.
PDF, Word, Excel, Images. SharePoint viendra plus tard.
"""
from pathlib import Path
from dataclasses import dataclass, field
import re


# PDF text extraction can return a title and a few labels from a diagram while
# losing the boxes, columns and hierarchy.  These markers make us run OCR in
# addition to normal extraction for pages likely to be charts or tables.
_VISUAL_PAGE_MARKERS = (
    "organization chart",
    "organisational chart",
    "organigramme",
    "institutional organization",
)
_SPARSE_TEXT_THRESHOLD = 150
_CORRUPTION_SYMBOLS = frozenset("&#$@")


@dataclass
class ParsedPage:
    text: str
    page: int | None = None
    ocr_used: bool = False


@dataclass
class ParsedDocument:
    document_name: str
    pages: list[ParsedPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def ocr_pages_count(self) -> int:
        return sum(1 for p in self.pages if p.ocr_used)


def _should_ocr_pdf_page(extracted_text: str) -> bool:
    """Return whether a page needs OCR despite having extractable PDF text."""
    normalized = extracted_text.casefold()
    return (
        len(normalized) < _SPARSE_TEXT_THRESHOLD
        or any(marker in normalized for marker in _VISUAL_PAGE_MARKERS)
        or _looks_corrupted(extracted_text)
    )


def _looks_corrupted(extracted_text: str) -> bool:
    symbol_count = sum(char in _CORRUPTION_SYMBOLS for char in extracted_text)
    corruption_ratio = symbol_count / max(len(extracted_text), 1)
    has_corrupted_sequences = bool(re.search(r"(?:[&#$@][A-Za-z0-9]){2,}", extracted_text))
    return symbol_count >= 8 and corruption_ratio >= 0.01 or has_corrupted_sequences


def parse_pdf(path: Path) -> ParsedDocument:
    import fitz  # PyMuPDF
    from app.ingestion.ocr import ocr_pdf_page, is_tesseract_available

    tesseract_ok = is_tesseract_available()

    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        ocr_used = False

        if _should_ocr_pdf_page(text):
            # A scanned page has no text at all.  A chart may have partial text,
            # but OCR can recover labels missed by PDF extraction; keep both.
            if tesseract_ok:
                ocr_text = ocr_pdf_page(page)
                if ocr_text:
                    if _looks_corrupted(text):
                        text = f"[OCR recovered text]\n{ocr_text}".strip()
                    else:
                        text = f"{text}\n\n[OCR visual content]\n{ocr_text}".strip() if text else ocr_text
                    ocr_used = True
            else:
                if not text:
                    print(
                        f"[warn] {path.name} page {i}: pas de texte et Tesseract "
                        f"indisponible -> page ignorée (voir README pour installer Tesseract)"
                    )
                else:
                    print(
                        f"[warn] {path.name} page {i}: page visuelle détectée, mais "
                        "Tesseract est indisponible -> texte PDF partiel conservé"
                    )

        if text:
            pages.append(ParsedPage(text=text, page=i, ocr_used=ocr_used))

    return ParsedDocument(document_name=path.name, pages=pages)


def parse_docx(path: Path) -> ParsedDocument:
    import docx

    doc = docx.Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ParsedDocument(document_name=path.name, pages=[ParsedPage(text=text, page=None)])


def parse_xlsx(path: Path) -> ParsedDocument:
    import pandas as pd

    xls = pd.ExcelFile(path)
    pages = []
    for sheet_name in xls.sheet_names:
        df = xls.parse(sheet_name)
        text = f"Feuille: {sheet_name}\n{df.to_string(index=False)}"
        pages.append(ParsedPage(text=text, page=None))
    return ParsedDocument(document_name=path.name, pages=pages)


def parse_image(path: Path) -> ParsedDocument:
    from app.ingestion.ocr import ocr_image_file, is_tesseract_available

    if not is_tesseract_available():
        print(f"[warn] {path.name}: Tesseract indisponible -> image ignorée")
        return ParsedDocument(document_name=path.name, pages=[])

    text = ocr_image_file(path)
    pages = [ParsedPage(text=text, page=None, ocr_used=True)] if text else []
    return ParsedDocument(document_name=path.name, pages=pages)


PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
}


def parse_file(path: Path) -> ParsedDocument | None:
    parser = PARSERS.get(path.suffix.lower())
    if parser is None:
        return None
    return parser(path)
