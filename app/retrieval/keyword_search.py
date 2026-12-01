"""
Recherche lexicale (BM25) en complément de la recherche vectorielle.

Pourquoi : sur ce corpus, plusieurs PDF ont une extraction de texte abîmée
(police mal encodée -> caractères illisibles) et ces chunks corrompus obtiennent
parfois un score de similarité cosinus anormalement élevé, ce qui peut faire
disparaître un chunk pertinent du top-k vectoriel (ex: une requête contenant un
nom d'entreprise précis comme "Managem" ne remontait pas le document qui le
mentionne explicitement). BM25 est un scoring lexical classique : un token rare
et exact comme un nom propre y pèse beaucoup, indépendamment des pathologies de
l'espace d'embedding -> bon filet de sécurité combiné à la recherche vectorielle
(cf. hybrid_search dans retriever.py).
"""
import re
from rank_bm25 import BM25Okapi

from app.config import settings

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Mots vides FR/EN à ignorer : sans ce filtre, un mot familier tapé par
# l'utilisateur sans apostrophe (ex: "cest" au lieu de "c'est" — notre tokenizer
# scinde "c'est" en "c"+"est", donc "cest" n'existe presque nulle part dans le
# corpus) devient statistiquement "rare" aux yeux de BM25 (IDF élevé) et peut
# dominer le score au détriment du vrai mot-clé de la question (ex: un nom
# d'entreprise). Liste courte et volontairement limitée aux mots grammaticaux
# les plus fréquents, pas une lemmatisation complète.
_STOPWORDS = frozenset(
    """
    le la les l un une des de du d ce cet cette ces cela ca qui que quoi quel
    quelle quels quelles est es suis sommes etes sont ete etre cest c cetait
    a au aux et ou pour dans sur avec sans par en vers chez comme mais donc or
    ni car ton ta tes son sa ses mon ma mes notre nos votre vos leur leurs
    je tu il elle on nous vous ils elles y en se sa
    the a an is are was were be been being of to in on at for with and or
    what who how why where when do does did
    """.split()
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class _BM25Index:
    def __init__(self, payloads: list[dict], bm25: BM25Okapi):
        self.payloads = payloads
        self.bm25 = bm25


_cached_index: _BM25Index | None = None
_cached_points_count: int | None = None


def _load_all_payloads(client) -> list[dict]:
    payloads: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            limit=300,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        payloads.extend(p.payload or {} for p in points)
        if offset is None:
            break
    return payloads


def _get_index(client) -> _BM25Index:
    """Construit l'index BM25 en mémoire à partir de tous les chunks indexés dans
    Qdrant, et le met en cache. Le cache est invalidé (rebuild) si le nombre de
    points a changé depuis la dernière construction — coût négligeable (un seul
    appel de métadonnées) et suffit à détecter une réingestion."""
    global _cached_index, _cached_points_count

    points_count = client.get_collection(settings.qdrant_collection).points_count
    if _cached_index is not None and _cached_points_count == points_count:
        return _cached_index

    payloads = _load_all_payloads(client)
    tokenized = [_tokenize(p.get("text", "")) for p in payloads]
    bm25 = BM25Okapi(tokenized) if tokenized else None

    _cached_index = _BM25Index(payloads, bm25)
    _cached_points_count = points_count
    return _cached_index


def search_keyword(client, question: str, top_k: int = 10) -> list[tuple[dict, float]]:
    """Retourne les top_k chunks (payload, score BM25) les plus pertinents lexicalement."""
    index = _get_index(client)
    if index.bm25 is None:
        return []

    scores = index.bm25.get_scores(_tokenize(question))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(index.payloads[i], float(scores[i])) for i in ranked if scores[i] > 0]
