"""
Vide entièrement la collection Qdrant, le graphe Neo4j et le journal d'ingestion,
pour repartir avec un index et un dashboard cohérents.

Usage:
    python -m app.ingestion.reset_index
Puis relance l'ingestion normalement:
    python -m app.ingestion.ingest
"""
from app.config import settings
from app.graph.graph_ingest import clear_graph
from app.ingestion.ingest import INGESTION_LOG_PATH
from app.retrieval.vector_store import get_client, ensure_collection


def reset_collection() -> None:
    try:
        clear_graph()
        print("Graphe Neo4j réinitialisé.")
    except Exception as exc:
        print(f"Graphe Neo4j non réinitialisé: {exc}")

    client = get_client()
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection in collections:
        client.delete_collection(settings.qdrant_collection)
        print(f"Collection '{settings.qdrant_collection}' supprimée.")
    ensure_collection(client)
    print(f"Collection '{settings.qdrant_collection}' recréée, vide.")

    INGESTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    INGESTION_LOG_PATH.write_text("{}\n", encoding="utf-8")
    print(f"Journal d'ingestion '{INGESTION_LOG_PATH}' réinitialisé.")


if __name__ == "__main__":
    reset_collection()
