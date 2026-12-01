from threading import Lock

import json
import uuid
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.auth import verify_chat_credentials
from app.models.schemas import AskRequest, AskResponse, IngestResponse, SummarizeRequest, SummarizeResponse
from app.ingestion.ingest import ingest_directory

router = APIRouter()
_INGESTION_LOCK = Lock()


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_chat_credentials)])
def ask(request: AskRequest):
    from app.orchestration.langgraph_flow import run_rag_pipeline
    from app.llm.memory import add_to_history

    thread_id = request.thread_id or str(uuid.uuid4())
    result = run_rag_pipeline(request.question, top_k=request.top_k, thread_id=thread_id)
    add_to_history(thread_id, request.question, result["answer"])
    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        route=result["route"],
        unverifiable_citations=result.get("unverifiable_citations", []),
        thread_id=thread_id,
    )


@router.post("/ask/stream", dependencies=[Depends(verify_chat_credentials)])
def ask_stream(request: AskRequest):
    thread_id = request.thread_id or str(uuid.uuid4())

    def events():
        from app.llm.memory import add_to_history
        from app.llm.client import LLMProviderError
        from app.orchestration.langgraph_flow import run_rag_pipeline

        try:
            result = run_rag_pipeline(request.question, top_k=request.top_k, thread_id=thread_id)
        except LLMProviderError as exc:
            payload = {
                "answer": str(exc),
                "sources": [],
                "route": "vector",
                "unverifiable_citations": [],
                "thread_id": thread_id,
            }
            yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            return
        add_to_history(thread_id, request.question, result["answer"])
        answer = result["answer"]
        for start in range(0, len(answer), 80):
            yield f"event: token\ndata: {json.dumps({'text': answer[start:start + 80]})}\n\n"
        payload = dict(result, thread_id=thread_id)
        payload["sources"] = [source.model_dump() for source in payload.get("sources", [])]
        yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_chat_credentials)])
def ingest(background_tasks: BackgroundTasks):
    if not _INGESTION_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Une ingestion est déjà en cours")

    def _run_ingest() -> None:
        try:
            ingest_directory()
        finally:
            _INGESTION_LOCK.release()

    background_tasks.add_task(_run_ingest)
    return IngestResponse(documents_processed=0, chunks_indexed=0)


@router.post("/summarize", response_model=SummarizeResponse, dependencies=[Depends(verify_chat_credentials)])
def summarize(request: SummarizeRequest):
    from app.retrieval.vector_store import get_client, get_document_chunks
    from app.llm.client import summarize_texts

    client = get_client()
    chunks = get_document_chunks(client, request.document_name)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=f"Aucun chunk indexé pour le document '{request.document_name}'",
        )

    texts = [c.get("text", "") for c in chunks]
    summary = summarize_texts(request.document_name, texts, language=request.language)
    return SummarizeResponse(
        document_name=request.document_name, summary=summary, chunks_used=len(chunks)
    )


@router.get("/health")
def health():
    checks = {}

    try:
        from app.retrieval.vector_store import get_client

        get_client().get_collections()
        checks["qdrant"] = "ok"
    except Exception:
        checks["qdrant"] = "unavailable"

    try:
        from app.llm.memory import _redis_client

        client = _redis_client()
        checks["redis"] = "ok" if client is not None else "unavailable"
    except Exception:
        checks["redis"] = "unavailable"

    try:
        from app.graph.neo4j_client import is_available

        checks["neo4j"] = "ok" if is_available() else "unavailable"
    except Exception:
        checks["neo4j"] = "unavailable"

    status = "ok" if checks.get("qdrant") == "ok" else "degraded"
    return {"status": status, "checks": checks}

