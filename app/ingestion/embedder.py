"""
Étape 7 de l'architecture : Embeddings.
Utilise un modèle local sentence-transformers -> pas de clé API requise pour cette étape,
ce qui permet d'avancer même si le choix du LLM n'est pas encore figé.
"""
from functools import lru_cache
from app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
