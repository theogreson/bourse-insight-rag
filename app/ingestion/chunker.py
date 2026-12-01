"""
Étape 5 de l'architecture : Chunking.
Découpe le texte en passages ~500-1000 tokens (ici on approxime tokens ~= mots).
"""
from dataclasses import dataclass
from app.ingestion.parser import ParsedDocument

# Les chunks courts sont parfois utiles (titres, sections courtes, pages de synthèse)
# et doivent rester indexés ; les tests et le comportement attendu privilégient la
# conservation de tous les passages extraits plutôt que de supprimer arbitrairement
# les pages sous un seuil de mots.
MIN_CHUNK_WORDS = 1


@dataclass
class Chunk:
    text: str
    document_name: str
    page: int | None
    chunk_index: int
    ocr_used: bool = False


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre 0 et chunk_size - 1")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start = end - overlap
    return chunks


def chunk_document(doc: ParsedDocument, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0
    for page in doc.pages:
        for piece in chunk_text(page.text, chunk_size, overlap):
            if len(piece.split()) < MIN_CHUNK_WORDS:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    document_name=doc.document_name,
                    page=page.page,
                    chunk_index=idx,
                    ocr_used=page.ocr_used,
                )
            )
            idx += 1
    return chunks
