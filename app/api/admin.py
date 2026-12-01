"""
Module 5 de l'architecture : Administration Dashboard (API).
Lit le journal d'ingestion (data/ingestion_log.json), expose des stats,
permet de supprimer un document (Qdrant + journal) et de déclencher une réindexation.
"""
import json
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from app.auth import verify_admin_credentials
from app.config import settings
from app.graph.graph_ingest import clear_document_graph
from app.retrieval.vector_store import get_client

router = APIRouter(prefix="/admin", dependencies=[Depends(verify_admin_credentials)])
_ADMIN_LOCK = Lock()
UPLOAD_DIR = Path("data/uploads")

LOG_PATH = Path("data/ingestion_log.json")


def _load_log() -> dict:
    if not LOG_PATH.exists():
        return {}
    return json.loads(LOG_PATH.read_text(encoding="utf-8"))


def _save_log(log: dict) -> None:
    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


@router.get("/documents")
def list_documents():
    return _load_log()


@router.get("/stats")
def stats():
    log = _load_log()
    total_docs = len(log)
    total_chunks = sum(d.get("chunks", 0) for d in log.values())
    ocr_pages = sum(d.get("ocr_pages", 0) for d in log.values())
    failed_docs = [name for name, d in log.items() if d.get("status") == "failed"]
    graph_unavailable = [
        name for name, d in log.items() if d.get("graph_status") == "unavailable"
    ]
    total_entities = sum(d.get("graph_entities", 0) for d in log.values())
    total_relations = sum(d.get("graph_relations", 0) for d in log.values())

    return {
        "total_documents": total_docs,
        "total_chunks": total_chunks,
        "ocr_pages_used": ocr_pages,
        "failed_documents": failed_docs,
        "graph_unavailable_documents": graph_unavailable,
        "graph_entities": total_entities,
        "graph_relations": total_relations,
    }


@router.delete("/documents/{document_name:path}")
def delete_document(document_name: str):
    log = _load_log()
    if document_name not in log:
        raise HTTPException(status_code=404, detail="Document non trouvé dans le journal")

    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[FieldCondition(key="document_name", match=MatchValue(value=document_name))]
        ),
    )
    try:
        clear_document_graph(document_name)
    except Exception:
        pass

    log.pop(document_name)
    _save_log(log)
    return {"deleted": document_name}


@router.post("/reindex", response_model=None)
def reindex(background_tasks: BackgroundTasks):
    if not _ADMIN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Une réindexation est déjà en cours")

    from app.graph.graph_ingest import clear_graph
    from app.ingestion.ingest import ingest_directory

    def _run_reindex() -> None:
        try:
            clear_graph()
            ingest_directory()
        finally:
            _ADMIN_LOCK.release()

    background_tasks.add_task(_run_reindex)
    return {"documents_processed": 0, "chunks_indexed": 0}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés")
    if not _ADMIN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Une ingestion est déjà en cours")
    safe_name = Path(file.filename).name
    if not safe_name or safe_name != file.filename:
        _ADMIN_LOCK.release()
        raise HTTPException(status_code=400, detail="Nom de fichier invalide")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / safe_name
    if destination.exists():
        _ADMIN_LOCK.release()
        raise HTTPException(status_code=409, detail="Ce document existe déjà")

    content = await file.read(settings.max_upload_size_bytes + 1)
    if len(content) > settings.max_upload_size_bytes:
        _ADMIN_LOCK.release()
        raise HTTPException(status_code=413, detail="Fichier trop volumineux")
    if not content.startswith(b"%PDF-"):
        _ADMIN_LOCK.release()
        raise HTTPException(status_code=400, detail="Le fichier n'est pas un PDF valide")
    destination.write_bytes(content)

    from app.ingestion.ingest import ingest_directory

    def _run_upload() -> None:
        try:
            ingest_directory(directory=str(UPLOAD_DIR), skip_graph=False)
        finally:
            _ADMIN_LOCK.release()

    background_tasks.add_task(_run_upload)
    return {"filename": safe_name, "status": "queued"}
