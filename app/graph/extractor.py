"""
Extraction d'entités/relations à partir du texte d'un document, via le LLM déjà
configuré (Ollama/Anthropic/OpenAI). C'est une version "légère" de GraphRAG
(cf. décision ouverte dans l'architecture : pipeline custom plus simple que le
Microsoft GraphRAG complet) — suffisante pour répondre à des questions du type
"qui est expert de X", "qui a écrit Y", "quel département gère Z".
"""
import json
import re
from app.llm.client import chat_completion

EXTRACTION_SYSTEM_PROMPT = """Tu extrais des entités et relations d'un texte d'entreprise.
Réponds UNIQUEMENT avec un objet JSON valide, sans texte autour, sans balises markdown.
Types d'entités autorisés: Person, Department, Topic.
Types de relations autorisés: WORKS_IN (Person->Department), EXPERT_ON (Person->Topic),
WRITTEN_BY (Document->Person), MANAGES (Department->Topic), RELATES_TO (générique).
Format exact:
{"entities": [{"name": "...", "type": "Person|Department|Topic"}],
 "relations": [{"from": "...", "to": "...", "type": "WORKS_IN|EXPERT_ON|WRITTEN_BY|MANAGES|RELATES_TO"}]}
Si aucune entité claire n'est identifiable, réponds {"entities": [], "relations": []}."""


def _extract_json(raw: str) -> dict:
    """Le LLM ajoute parfois des ```json ... ``` ou du texte autour — on isole le JSON."""
    raw = raw.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"entities": [], "relations": []}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"entities": [], "relations": []}


_EXCERPT_SIZE = 3000
# 2 plutôt que 3 : chaque extrait = un appel LLM séquentiel supplémentaire à l'ingestion,
# ce qui pèse sur les machines qui font tourner un modèle local (Ollama) déjà lourd en RAM.
_MAX_EXCERPTS = 2


def _sample_excerpts(text: str, excerpt_size: int = _EXCERPT_SIZE, max_excerpts: int = _MAX_EXCERPTS) -> list[str]:
    """Échantillonne des extraits répartis sur tout le document plutôt que de ne lire
    que le début. Sur un rapport de plusieurs dizaines de pages, les premiers ~4000
    caractères sont souvent une page de garde / un sommaire sans entité nommée, ce qui
    faisait remonter `graph_entities: 0` pour la plupart des documents longs.
    Avec 2 extraits on couvre début + fin (souvent la partie la plus riche en entités
    nommées : signataires, contacts, annexes) ; un 3e extrait ajouterait le milieu."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= excerpt_size:
        return [text]
    if max_excerpts <= 1:
        return [text[:excerpt_size]]

    if max_excerpts == 2:
        positions = [0, max(0, len(text) - excerpt_size)]
    else:
        positions = [0, len(text) // 2 - excerpt_size // 2, len(text) - excerpt_size]
        positions = [max(0, p) for p in positions[:max_excerpts]]

    positions = sorted(set(positions))
    return [text[p : p + excerpt_size] for p in positions]


def _merge_extractions(results: list[dict]) -> dict:
    """Fusionne les entités/relations extraites de plusieurs extraits, en dédupliquant
    par nom (insensible à la casse)."""
    entities: dict[tuple[str, str], dict] = {}
    for data in results:
        for e in data.get("entities", []):
            name = (e.get("name") or "").strip()
            if not name:
                continue
            entities[(name.lower(), e.get("type", ""))] = {"name": name, "type": e.get("type", "")}

    relations: dict[tuple[str, str, str], dict] = {}
    for data in results:
        for r in data.get("relations", []):
            from_name = (r.get("from") or "").strip()
            to_name = (r.get("to") or "").strip()
            if not from_name or not to_name:
                continue
            key = (from_name.lower(), to_name.lower(), r.get("type", ""))
            relations[key] = {"from": from_name, "to": to_name, "type": r.get("type", "")}

    return {"entities": list(entities.values()), "relations": list(relations.values())}


def extract_entities_relations(text: str) -> dict:
    excerpts = _sample_excerpts(text)
    if not excerpts:
        return {"entities": [], "relations": []}

    # un appel LLM par extrait (jusqu'à _MAX_EXCERPTS) -> plus lent à l'ingestion mais
    # couvre tout le document au lieu de seulement son début, coût acceptable car c'est
    # une opération d'indexation (asynchrone/hors ligne), pas une opération de requête
    results = [_extract_json(chat_completion(EXTRACTION_SYSTEM_PROMPT, excerpt)) for excerpt in excerpts]
    return _merge_extractions(results)
