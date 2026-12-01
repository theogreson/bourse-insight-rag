"""
Étape 8 de l'architecture : Vector Database (Qdrant).
Encapsule la création de la collection, l'indexation et la recherche.
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import uuid

from app.config import settings

_EMBEDDING_DIM = 384  # dimension du modèle all-MiniLM-L6-v2
_ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def get_client() -> QdrantClient:
    # The local Docker service exposes HTTP on port 6333. QdrantClient assumes
    # HTTPS when an API key is supplied unless the transport is specified.
    kwargs = {"host": settings.qdrant_host, "port": settings.qdrant_port, "https": False}
    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key
    return QdrantClient(**kwargs)


def ensure_collection(client: QdrantClient) -> None:
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection not in collections:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=_EMBEDDING_DIM, distance=Distance.COSINE),
        )


def _deterministic_id(document_name: str, chunk_index: int) -> str:
    """
    ID stable dérivé du nom de document + index de chunk. Réindexer le même
    document écrase ses anciens points au lieu de créer des doublons (ce qui
    arrivait avant avec un uuid4 aléatoire à chaque exécution).
    """
    return str(uuid.uuid5(_ID_NAMESPACE, f"{document_name}::{chunk_index}"))


def delete_document_points(client: QdrantClient, document_name: str) -> None:
    """Supprime tous les points existants d'un document avant réindexation (sécurité en plus des IDs déterministes)."""
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[FieldCondition(key="document_name", match=MatchValue(value=document_name))]
        ),
    )


def document_exists(client: QdrantClient, document_name: str) -> bool:
    """Return whether Qdrant already contains at least one chunk for a document."""
    points, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter=Filter(
            must=[FieldCondition(key="document_name", match=MatchValue(value=document_name))]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return bool(points)


def upsert_chunks(client: QdrantClient, chunks: list[dict], vectors: list[list[float]]) -> None:
    points = [
        PointStruct(
            id=_deterministic_id(chunk["document_name"], chunk["chunk_index"]),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)


def get_document_chunks(client: QdrantClient, document_name: str) -> list[dict]:
    """Récupère tous les chunks indexés d'un document (triés par chunk_index), pour la
    synthèse automatique. Utilise `scroll` (pas `search`) car on veut tout le document,
    pas les passages les plus proches d'une requête."""
    payloads: list[dict] = []
    offset = None
    doc_filter = Filter(
        must=[FieldCondition(key="document_name", match=MatchValue(value=document_name))]
    )
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=doc_filter,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        payloads.extend(p.payload or {} for p in points)
        if offset is None:
            break
    payloads.sort(key=lambda p: p.get("chunk_index", 0))
    return payloads


def search(client: QdrantClient, query_vector: list[float], top_k: int = 5):
    # on sur-échantillonne puis on déduplique par (document, page, texte) au cas où
    # d'anciens doublons traînent encore dans la base (avant ce correctif)
    raw_limit = max(top_k * 3, 15)
    results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=raw_limit,
    )
    seen = set()
    deduped = []
    for hit in results:
        payload = hit.payload or {}
        key = (payload.get("document_name"), payload.get("page"), payload.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(hit)
        if len(deduped) >= top_k:
            break
    return deduped
