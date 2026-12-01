"""
Étape 3 de l'architecture : OCR.
Utilisé quand une page de PDF n'a pas de texte extractible (scan), ou pour
les fichiers image directs (Module 1 — sources: "Images").

Nécessite Tesseract installé sur le système (pas juste le package Python) :
- Windows : https://github.com/UB-Mannheim/tesseract/wiki  (puis ajouter au PATH,
  ou renseigner pytesseract.pytesseract.tesseract_cmd)
- macOS  : brew install tesseract
- Linux  : apt install tesseract-ocr
"""
from pathlib import Path


def ocr_pdf_page(page) -> str:
    """OCR une page PyMuPDF (fitz.Page) rendue en image."""
    import pytesseract
    from PIL import Image
    import io

    pix = page.get_pixmap(dpi=300)  # DPI plus haut = meilleure précision, plus lent
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    text = pytesseract.image_to_string(img, lang="fra+eng")
    return text.strip()


def ocr_image_file(path: Path) -> str:
    """OCR direct d'un fichier image (png, jpg, ...)."""
    import pytesseract
    from PIL import Image

    img = Image.open(path)
    text = pytesseract.image_to_string(img, lang="fra+eng")
    return text.strip()


def is_tesseract_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False
