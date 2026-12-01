"""
Module 3 de l'architecture : requêtes du graphe pour les questions relationnelles
("qui est expert de X", "qui a écrit Y", "quel département gère Z").
"""
import re
from difflib import SequenceMatcher

from app.graph.neo4j_client import run_query

_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "qui", "que", "quoi",
    "est", "sont", "quel", "quelle", "quels", "quelles", "dans", "sur", "pour", "avec",
    "the", "is", "are", "who", "what", "which", "on", "in", "for", "of", "and", "or",
}


def find_experts_on(topic: str) -> list[str]:
    query = """
    MATCH (p:Person)-[:EXPERT_ON]->(t:Topic)
    WHERE toLower(t.name) CONTAINS toLower($topic)
    RETURN DISTINCT p.name AS expert
    """
    return [r["expert"] for r in run_query(query, topic=topic)]


def find_document_authors(document_name: str) -> list[str]:
    query = """
    MATCH (d:Document {name: $doc})<-[:WRITTEN_BY]-(p:Person)
    RETURN DISTINCT p.name AS author
    """
    return [r["author"] for r in run_query(query, doc=document_name)]


def related_entities(entity_name: str, limit: int = 10) -> list[dict]:
    """Recherche floue : toute entité dont le nom apparaît dans la requête."""
    query = """
    MATCH (n)-[r]-(m)
    WHERE toLower(n.name) CONTAINS toLower($name)
    RETURN type(r) AS relation, n.name AS from_entity, m.name AS to_entity, labels(m) AS to_type
    LIMIT $limit
    """
    return run_query(query, name=entity_name, limit=limit)


def _significant_words(name: str) -> set[str]:
    return {w for w in re.findall(r"[\w\-]+", name.lower()) if len(w) >= 3 and w not in _STOPWORDS}


def _list_entity_names() -> list[dict]:
    query = "MATCH (n) WHERE n.name IS NOT NULL RETURN DISTINCT n.name AS name"
    return run_query(query)


def _match_entities_in_question(question: str, entity_names: list[str], max_matches: int = 5) -> list[str]:
    """Recherche floue par recouvrement de mots plutôt que sous-chaîne exacte : l'ancienne
    version exigeait que le nom complet de l'entité apparaisse tel quel dans la question
    (`question CONTAINS n.name`), ce qui ratait la plupart des questions réelles — ex.
    l'entité Topic "Finance d'entreprise" ne matchait jamais "qui est expert en finance ?".
    Ici on compare les mots significatifs, avec un repli sur une similarité de chaîne pour
    tolérer les variantes/fautes de frappe."""
    question_lower = question.lower()
    question_words = _significant_words(question)

    scored: list[tuple[float, str]] = []
    for name in entity_names:
        if not name:
            continue
        name_words = _significant_words(name)
        if name_words:
            overlap = len(name_words & question_words)
            score = overlap / len(name_words) if overlap else SequenceMatcher(None, name.lower(), question_lower).ratio()
        else:
            score = SequenceMatcher(None, name.lower(), question_lower).ratio()
        if score >= 0.5:
            scored.append((score, name))

    scored.sort(key=lambda x: x[0], reverse=True)
    seen: set[str] = set()
    matches: list[str] = []
    for _, name in scored:
        if name in seen:
            continue
        seen.add(name)
        matches.append(name)
        if len(matches) >= max_matches:
            break
    return matches


def search_graph_for_question(question: str, limit: int = 15) -> str:
    """
    Recherche floue : identifie les entités du graphe dont le nom recoupe la question
    (mots significatifs communs, ou similarité de chaîne en repli), puis remonte leur
    voisinage direct.
    """
    entities = _list_entity_names()
    if not entities:
        return ""

    matched_names = _match_entities_in_question(question, [e["name"] for e in entities])
    if not matched_names:
        return ""

    query = """
    MATCH (n)-[r]-(m)
    WHERE n.name IN $names
    RETURN DISTINCT type(r) AS relation, n.name AS from_entity, m.name AS to_entity, labels(m) AS to_type
    LIMIT $limit
    """
    results = run_query(query, names=matched_names, limit=limit)
    if not results:
        return ""
    lines = [f"{r['from_entity']} --{r['relation']}--> {r['to_entity']} ({r['to_type'][0]})" for r in results]
    return "\n".join(lines)
