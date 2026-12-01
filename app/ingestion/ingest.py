"""
Script à lancer manuellement (ou via l'endpoint /ingest) pour indexer
tous les documents du dossier DOCUMENTS_DIR dans Qdrant.

Usage:
    python -m app.ingestion.ingest
    python -m app.ingestion.ingest --only-new
    python -m app.ingestion.ingest --directory path/to/documents --only-new
"""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

from app.config import settings
from app.ingestion.parser import parse_file
from app.ingestion.chunker import chunk_document
from app.ingestion.embedder import embed_texts
from app.retrieval.vector_store import (
    delete_document_points,
    document_exists,
    ensure_collection,
    get_client,
    upsert_chunks,
)

# Journal simple d'ingestion (lu par le futur dashboard admin — Module 5)
INGESTION_LOG_PATH = Path("data/ingestion_log.json")


def _document_identity(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _load_log() -> dict:
    if INGESTION_LOG_PATH.exists():
        return json.loads(INGESTION_LOG_PATH.read_text(encoding="utf-8"))
    return {}


def _save_log(log: dict) -> None:
    INGESTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    INGESTION_LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


def ingest_directory(
    directory: str | None = None,
    skip_graph: bool = False,
    only_new: bool = False,
) -> tuple[int, int]:
    directory = Path(directory or settings.documents_dir)
    client = get_client()
    ensure_collection(client)

    # Vérifié une seule fois pour tout le batch plutôt qu'à chaque document : sinon
    # chaque document paie le coût d'une tentative de connexion avant d'échouer,
    # ce qui peut faire gonfler l'ingestion de dizaines de minutes quand Neo4j est
    # simplement éteint.
    graph_available = False
    if not skip_graph:
        from app.graph.neo4j_client import is_available as neo4j_is_available

        graph_available = neo4j_is_available()
        if not graph_available:
            print("[warn] Neo4j indisponible -> graphe non alimenté pour cette ingestion")

    log = _load_log()
    docs_processed = 0
    chunks_indexed = 0

    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        document_name = _document_identity(path, directory)

        if only_new and document_exists(client, document_name):
            print(f"[skip] déjà indexé: {document_name}")
            continue

        parsed = parse_file(path)
        if parsed is None:
            print(f"[skip] format non supporté: {document_name}")
            continue
        parsed.document_name = document_name

        chunks = chunk_document(parsed, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            print(f"[skip] aucun texte extrait: {document_name}")
            log[document_name] = {
                "status": "failed",
                "reason": "aucun texte extrait (voir OCR/Tesseract si scan)",
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "chunks": 0,
                "ocr_pages": 0,
            }
            continue

        # supprime les anciens points de ce document avant réindexation (évite les doublons
        # si le document a déjà été ingéré une fois, ou avec l'ancien schéma d'IDs aléatoires)
        delete_document_points(client, document_name)

        texts = [c.text for c in chunks]
        vectors = embed_texts(texts)
        payloads = [
            {
                "text": c.text,
                "document_name": c.document_name,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "ocr_used": c.ocr_used,
            }
            for c in chunks
        ]
        upsert_chunks(client, payloads, vectors)

        docs_processed += 1
        chunks_indexed += len(chunks)
        ocr_pages = parsed.ocr_pages_count
        print(
            f"[ok] {document_name}: {len(chunks)} chunks indexés"
            + (f" ({ocr_pages} page(s) via OCR)" if ocr_pages else "")
        )

        graph_info = {"entities_added": 0, "relations_added": 0, "graph_status": "skipped"}
        if graph_available:
            try:
                from app.graph.graph_ingest import ingest_document_into_graph

                graph_info = ingest_document_into_graph(document_name, parsed.full_text)
                graph_info["graph_status"] = "ok"
                print(
                    f"      -> graphe: {graph_info['entities_added']} entités, "
                    f"{graph_info['relations_added']} relations"
                )
            except Exception as e:
                graph_info["graph_status"] = "unavailable"
                print(f"      -> graphe non alimenté (erreur inattendue): {e}")
        else:
            graph_info["graph_status"] = "unavailable"

        log[document_name] = {
            "status": "indexed",
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "chunks": len(chunks),
            "ocr_pages": ocr_pages,
            "graph_status": graph_info["graph_status"],
            "graph_entities": graph_info["entities_added"],
            "graph_relations": graph_info["relations_added"],
        }
        _save_log(log)

    _save_log(log)
    return docs_processed, chunks_indexed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexe les documents dans Qdrant.")
    parser.add_argument(
        "--directory",
        help="Dossier à parcourir (par défaut : DOCUMENTS_DIR défini dans .env).",
    )
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="Ignore les documents dont le nom existe déjà dans Qdrant.",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="N'alimente pas Neo4j pendant cette ingestion.",
    )
    args = parser.parse_args()
    docs, chunks = ingest_directory(
        directory=args.directory,
        skip_graph=args.skip_graph,
        only_new=args.only_new,
    )
    print(f"\nTerminé: {docs} documents, {chunks} chunks indexés dans Qdrant.")
