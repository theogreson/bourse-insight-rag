"""Module de mémoire conversationnelle et de réécriture de requêtes (Query Rewriting).
Permet de maintenir un historique par session (en mémoire) et de transformer
une question avec pronoms / contexte (ex: "Qui est son directeur ?") en une
question autonome exploitable par le RAG.
"""
import json
from typing import Dict, List, Tuple
from app.llm.client import chat_completion
from app.config import settings

# Stockage en mémoire des historiques par session: {session_id: [(role, text), ...]}
_SESSION_STORIES: Dict[str, List[Tuple[str, str]]] = {}
_MAX_HISTORY_TURNS = 5  # Conserve les 5 derniers échanges pour éviter de saturer le contexte
_REDIS_KEY_PREFIX = "rag:conversation:"


def _redis_client():
    try:
        import importlib
        redis = importlib.import_module("redis")
        client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        client.ping()
        return client
    except Exception:
        return None


def get_history(session_id: str) -> List[Tuple[str, str]]:
    client = _redis_client()
    if client is not None:
        raw = client.get(_REDIS_KEY_PREFIX + session_id)
        if raw:
            return [tuple(item) for item in json.loads(raw)]
    return list(_SESSION_STORIES.get(session_id, []))


def add_to_history(session_id: str, question: str, answer: str) -> None:
    history = get_history(session_id)
    history.append(("user", question))
    history.append(("assistant", answer))
    
    # Garde uniquement les N derniers tours
    if len(history) > (_MAX_HISTORY_TURNS * 2):
        history = history[-(_MAX_HISTORY_TURNS * 2):]
    client = _redis_client()
    if client is not None:
        client.setex(
            _REDIS_KEY_PREFIX + session_id,
            settings.memory_ttl_seconds,
            json.dumps(history, ensure_ascii=False),
        )
    _SESSION_STORIES[session_id] = history


def summarize_history(session_id: str) -> str:
    history = get_history(session_id)
    if not history:
        return ""
    formatted = "\n".join(
        f"{'Utilisateur' if role == 'user' else 'Assistant'}: {text}"
        for role, text in history
    )
    prompt = (
        "Résume cette conversation en conservant les entités, documents, dates et faits "
        "nécessaires pour comprendre une question de suivi. Réponds uniquement avec le résumé.\n\n"
        f"Conversation:\n{formatted}"
    )
    try:
        return chat_completion(
            "Tu produis des résumés courts et fidèles de conversations d'entreprise.",
            prompt,
            max_tokens=250,
        ).strip()
    except Exception:
        return formatted


def rewrite_query_with_history(session_id: str, current_question: str) -> str:
    """
    Transforme une question ambigüe ou liée au contexte de la conversation en une 
    question totalement autonome en utilisant l'historique récent.
    Si l'historique est vide, renvoie la question telle quelle.
    """
    history = get_history(session_id)
    if not history:
        return current_question

    # Formate l'historique pour le prompt du LLM
    formatted_history = ""
    for role, text in history:
        prefix = "Utilisateur" if role == "user" else "Assistant"
        formatted_history += f"{prefix}: {text}\n"

    system_prompt = (
        "Tu es un assistant spécialisé en réécriture de requêtes pour un moteur de recherche d'entreprise. "
        "À partir de l'historique de conversation et de la nouvelle question de l'utilisateur, "
        "reformule la nouvelle question pour qu'elle devienne TOTALEMENT AUTONOME et explicite "
        "(en remplaçant les pronoms comme 'il', 'elle', 'son', 'cette entreprise' par les entités réelles mentionnées dans l'historique). "
        "Ne réponds pas à la question, donne UNIQUEMENT la question reformulée, sans fioritures."
    )

    user_prompt = (
        f"Historique de discussion:\n{formatted_history}\n\n"
        f"Nouvelle question: {current_question}\n\n"
        "Question autonome reformulée :"
    )

    try:
        rewritten = chat_completion(system_prompt, user_prompt, max_tokens=150)
        cleaned = rewritten.strip().strip('"\'')
        return cleaned if cleaned else current_question
    except Exception:
        # En cas de problème avec le LLM pour la réécriture, on fallback sur la question d'origine
        return current_question
