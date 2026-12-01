"""
Module 3 de l'architecture : Retrieval Pipeline.
Recherche hybride : vectorielle (Qdrant) + lexicale (BM25) + RE-RANKING (Cross-Encoder).

Pourquoi cette architecture :
1. Hybride (Vector + BM25) : La recherche vectorielle seule est parfois peu fiable sur des noms propres
   ou des sigles spécifiques. Le BM25 assure une correspondance lexicale exacte.
2. Re-ranking (Cross-Encoder) : Après avoir récupéré un large éventail de candidats via les deux méthodes,
   un modèle de Cross-Encoder analyse les paires (Question, Chunk) pour calculer un score de pertinence
   réel, éliminant ainsi les faux positifs sémantiques.
"""
from typing import List, Dict, Tuple, Optional
from sentence_transformers import CrossEncoder
from app.ingestion.embedder import embed_query
from app.retrieval.vector_store import get_client, search
from app.retrieval.keyword_search import search_keyword
from app.models.schemas import SourceChunk
from app.retrieval.keyword_search import _tokenize

# Configuration
_CANDIDATE_MULTIPLIER = 2
_BM25_RELATIVE_THRESHOLD = 0.7
# Modèle de re-ranking léger et performant
_RE_RANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Singleton pour le re-ranker afin d'éviter de le recharger à chaque requête
_re_ranker: Optional[CrossEncoder] = None

def _get_re_ranker() -> CrossEncoder:
    global _re_ranker
    if _re_ranker is None:
        print(f"Loading Re-ranker model: {_RE_RANKER_MODEL}...")
        _re_ranker = CrossEncoder(_RE_RANKER_MODEL)
    return _re_ranker

def _chunk_key(payload: dict) -> tuple:
    return (payload.get("document_name"), payload.get("page"), payload.get("text"))


def _document_match_bonus(question: str, document_name: str) -> float:
    """Keep exact issuer/year mentions from being lost in semantic re-ranking."""
    question_tokens = set(_tokenize(question))
    document_tokens = set(_tokenize(document_name.replace("_", " ").replace("-", " ")))
    meaningful_tokens = {token for token in document_tokens if len(token) >= 4}
    if meaningful_tokens and meaningful_tokens.issubset(question_tokens):
        return 8.0
    return 0.0

def retrieve(question: str, top_k: int = 5) -> List[SourceChunk]:
    client = get_client()
    candidate_k = max(top_k * _CANDIDATE_MULTIPLIER, 12)

    # 1. Récupération des candidats (Hybride)
    query_vector = embed_query(question)
    vector_hits = search(client, query_vector, top_k=candidate_k)
    keyword_hits = search_keyword(client, question, top_k=candidate_k)

    selected_candidates: Dict[tuple, Dict] = {}

    # Extraction des candidats vectoriels
    if vector_hits:
        for hit in vector_hits:
            payload = hit.payload or {}
            key = _chunk_key(payload)
            if key not in selected_candidates:
                selected_candidates[key] = {"payload": payload, "score": hit.score}

    # Extraction des candidats BM25
    if keyword_hits:
        top_bm25_score = keyword_hits[0][1]
        min_bm25_score = top_bm25_score * _BM25_RELATIVE_THRESHOLD
        for payload, bm25_score in keyword_hits:
            if bm25_score < min_bm25_score:
                break
            key = _chunk_key(payload)
            if key not in selected_candidates:
                # Normalisation initiale pour la fusion
                selected_candidates[key] = {"payload": payload, "score": bm25_score / top_bm25_score}

    if not selected_candidates:
        return []

    # 2. PHASE DE RE-RANKING (L'UPGRADE)
    re_ranker = _get_re_ranker()
    candidate_list = list(selected_candidates.values())

    # Préparation des paires (Question, Texte)
    pairs = [(question, c["payload"].get("text", "")) for c in candidate_list]

    # Calcul des scores de pertinence profonde
    rerank_scores = re_ranker.predict(pairs)

    # Attribution des scores
    for i, score in enumerate(rerank_scores):
        candidate_list[i]["rerank_score"] = score

    # 3. Tri final par le score de re-ranking
    for candidate in candidate_list:
        candidate["final_score"] = candidate["rerank_score"] + _document_match_bonus(
            question, candidate["payload"].get("document_name", "")
        )
    candidate_list.sort(key=lambda x: x["final_score"], reverse=True)
    final_selection = candidate_list[:top_k]
    return [
        SourceChunk(
            text=c["payload"].get("text", ""),
            document_name=c["payload"].get("document_name", "unknown"),
            page=c["payload"].get("page"),
            chunk_index=c["payload"].get("chunk_index"),
            score=float(c["final_score"]),
        )
        for c in final_selection
    ]

