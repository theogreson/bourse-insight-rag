"""
Client LLM pluggable. `chat_completion` est la primitive générique réutilisée
partout (génération de réponse RAG, extraction d'entités pour le graphe,
classification de requêtes dans LangGraph) — un seul endroit à changer si on
change de provider.
"""
import re
import time

from app.config import settings
from app.models.schemas import SourceChunk

# --- System prompts -----------------------------------------------------
#
# Keep this prompt compact and explicit. Small models are more likely to follow
# a short instruction than a long one. The key is to separate two rules:
# 1) answer only from the retrieved chunks
# 2) keep the answer in the same language as the user's question
# These two rules must be stated clearly and without mixing source-language
# wording into the output instruction.
RAG_SYSTEM_PROMPT_BASE = """Tu es l'assistant documentaire interne de la Bourse de Casablanca.

RÈGLE DE LANGUE, PRIORITÉ ABSOLUE :
1. Identifie d'abord la langue dominante de la QUESTION de l'utilisateur.
2. Rédige toute la réponse dans cette même langue, du premier au dernier mot.
    Respecte exactement la langue de la question.
3. Ne choisis jamais la langue des documents récupérés comme langue de réponse.
4. Si les documents sont en français mais que la question est en anglais, réponds en anglais.
    Si la question est en arabe ou en darija, réponds en arabe ou en darija respectivement.
5. Ne mélange jamais les langues. Traduis les faits des documents si nécessaire, sans changer
    leur sens, leurs chiffres, leurs noms propres ou leurs termes techniques.

RÈGLE DE CONTENU : réponds UNIQUEMENT à partir des chunks fournis. N'utilise pas tes connaissances
générales, les noms de fichiers seuls, des suppositions ou des informations externes.
N'ajoute aucun fait qui ne soit pas explicitement présent dans les chunks.
Do not rephrase, do not invent, and do not add facts beyond the chunks.
Réponds en 1 à 5 phrases courtes et directes. Si l'information manque dans les chunks,
dis clairement, dans la langue de la question, qu'elle n'a pas été trouvée dans les documents indexés."""

LANGUAGE_INSTRUCTION = {
    "ar": "أجب باللغة العربية فقط. لا تغير اللغة أبداً، حتى إذا كان السياق باللغة الفرنسية أو الإنجليزية.",
    "darija": (
        "جاوب بالدارجة المغربية فقط. حتى إلا كان السياق بالفرنسية، خص الجواب يبقى "
        "بالدارجة وما تجاوبش بالفرنسية ولا بالإنجليزية."
    ),
    # The model sees the original question.  This avoids maintaining a fragile
    # language classifier for every language while preventing it from copying the
    # (often French) language of the retrieved documents.
    "same": (
        "MANDATORY: detect the dominant language of the user's question and answer entirely "
        "in that language. Never use the language of the source chunks as a fallback. Do not "
        "switch language mid-answer, and translate source facts when necessary. Answer in "
        "exactly the same language as the user's question."
    ),
}

# Summaries have an explicit language requested by the API, so they do not use
# the question-based rule above.
SUMMARY_LANGUAGE_INSTRUCTION = {
    "en": "Answer in English. Do not switch language.",
    "fr": "Réponds en français. Ne change pas de langue.",
    "ar": "أجب باللغة العربية. لا تغير اللغة.",
    "darija": LANGUAGE_INSTRUCTION["darija"],
}


def _build_system_prompt(language: str) -> str:
    return f"{RAG_SYSTEM_PROMPT_BASE}\n{LANGUAGE_INSTRUCTION.get(language, LANGUAGE_INSTRUCTION['same'])}"


# --- Provider error handling / retry -------------------------------------

class LLMProviderError(RuntimeError):
    """Levée après épuisement des tentatives sur un appel provider. Enveloppe
    l'exception d'origine pour que l'appelant (route FastAPI, etc.) puisse
    répondre proprement au lieu de laisser fuiter une exception SDK brute."""


_MAX_RETRIES = 3
_RETRY_BASE_DELAY_SECONDS = 1.0


def _is_daily_token_limit(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    message = str(error).lower()
    return status_code == 429 and ("tokens per day" in message or "tpd" in message)


def _with_retry(func, *args, **kwargs):
    """Retry avec backoff exponentiel simple (1s, 2s, 4s). Pas de dépendance
    externe (tenacity, etc.) pour garder ce module autonome. Couvre les
    erreurs transitoires (rate limit, timeout, erreur réseau) qui seraient
    sinon propagées telles quelles jusqu'à l'utilisateur final."""
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - on veut vraiment tout capturer ici
            last_error = exc
            if _is_daily_token_limit(exc):
                raise LLMProviderError(
                    "La limite quotidienne de tokens du provider LLM est atteinte. "
                    "Réessayez après le renouvellement du quota ou changez de modèle/provider."
                ) from exc
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
    raise LLMProviderError(
        f"Échec de l'appel au provider LLM après {_MAX_RETRIES} tentatives: {last_error}"
    ) from last_error


# --- Ollama : provider local (CPU), désactivé pour l'instant au profit de Groq (cloud,
# bien plus rapide sur cette machine). A réactiver plus tard (LLM_PROVIDER=ollama dans
# .env) sur la machine avec un meilleur GPU. Code gardé intact en attendant. ---
def _chat_ollama(system: str, user: str, max_tokens: int = 500) -> str:
    import ollama

    client = ollama.Client(host=settings.ollama_host)
    response = client.chat(
        model=settings.ollama_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        options={"num_predict": max_tokens},  # borne la longueur générée -> plus rapide
    )
    return response["message"]["content"]


def _chat_groq(system: str, user: str, max_tokens: int | None = None) -> str:
    """Groq expose une API compatible OpenAI (endpoint différent) -> on réutilise le
    SDK openai déjà présent au lieu d'ajouter une dépendance supplémentaire."""
    from openai import OpenAI

    client = OpenAI(api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1")
    completion = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        # gpt-oss est un modèle de raisonnement : sans borner l'effort, une partie du
        # budget max_tokens part dans la trace de raisonnement plutôt que la réponse,
        # ce qui peut tronquer les réponses courtes (résumés de chunks, etc.). Le SDK
        # openai installé ne connaît pas ce paramètre Groq -> passé via extra_body.
        extra_body={"reasoning_effort": "low"},
        **({"max_tokens": max_tokens} if max_tokens is not None else {}),
    )
    return completion.choices[0].message.content


def _chat_anthropic(system: str, user: str, max_tokens: int = 1000) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    message = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    # Ne pas supposer que le premier bloc est du texte : si des tools sont
    # ajoutés plus tard, ou si la réponse est vide, message.content[0] peut
    # être un tool_use block ou lever un IndexError. On filtre explicitement
    # les blocs texte et on les concatène.
    text_blocks = [block.text for block in message.content if block.type == "text"]
    if not text_blocks:
        raise LLMProviderError(
            "Réponse Anthropic sans bloc texte exploitable (peut-être un tool_use ou "
            "une réponse vide)."
        )
    return "".join(text_blocks)


def _chat_openai(system: str, user: str, max_tokens: int | None = None) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    completion = client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        **({"max_tokens": max_tokens} if max_tokens is not None else {}),
    )
    return completion.choices[0].message.content


def chat_completion(system: str, user: str, max_tokens: int | None = None) -> str:
    """Primitive générique : envoie system+user au provider configuré, renvoie le texte.
    `max_tokens` est optionnel : chaque provider garde son défaut habituel si non fourni,
    ce qui laisse `generate_answer` inchangé tout en permettant à d'autres appelants
    (ex: résumé automatique) de demander des réponses plus longues.
    Chaque appel passe par `_with_retry` : une erreur transitoire du provider (rate
    limit, timeout réseau) est retentée avec backoff avant de remonter en LLMProviderError."""
    if settings.llm_provider == "ollama":
        return _with_retry(
            _chat_ollama, system, user,
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        )
    elif settings.llm_provider == "anthropic":
        return _with_retry(
            _chat_anthropic, system, user,
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        )
    elif settings.llm_provider == "openai":
        return _with_retry(_chat_openai, system, user, max_tokens=max_tokens)
    elif settings.llm_provider == "groq":
        return _with_retry(_chat_groq, system, user, max_tokens=max_tokens)
    else:
        raise ValueError(f"LLM_PROVIDER inconnu: {settings.llm_provider}")


_CITED_FILENAME_PATTERN = re.compile(
    r"[\w\-.]+\.(?:pdf|docx?|xlsx?|pptx?|txt|csv)", re.IGNORECASE
)

# Groq's current on-demand tier allows 8,000 tokens per minute. OCR can contain
# malformed sequences that consume close to one token per character, so this is
# intentionally much smaller than a normal prose context window. It leaves room
# for prompt overhead and a 600-token answer even for badly extracted PDFs.
_MAX_SOURCE_CONTEXT_CHARS = 6_000
_MAX_GRAPH_CONTEXT_CHARS = 1_000
_ANSWER_MAX_TOKENS = 600
_TRUNCATION_MARKER = "\n[... context truncated]"


def _normalize_name(name: str) -> str:
    return name.strip().strip(".,;:()[]\"'").lower()


def verify_citations(answer: str, sources: list[SourceChunk]) -> tuple[list[SourceChunk], list[str]]:
    """Ne fait pas confiance à ce que le LLM prétend avoir cité : recoupe chaque nom de
    fichier mentionné dans la réponse avec les sources réellement récupérées par la
    recherche vectorielle. Retourne (sources effectivement citées dans le texte,
    noms de fichiers cités mais absents des sources récupérées -> citation potentiellement
    hallucinée, à afficher comme non vérifiée plutôt qu'à faire passer pour fiable)."""
    known_names = {_normalize_name(s.document_name) for s in sources}
    mentioned = {_normalize_name(m.group(0)) for m in _CITED_FILENAME_PATTERN.finditer(answer)}

    cited_sources = [s for s in sources if _normalize_name(s.document_name) in mentioned]
    unverifiable = sorted(name for name in mentioned if name not in known_names)
    return cited_sources, unverifiable


def _build_context(sources: list[SourceChunk], graph_context: str = "") -> str:
    blocks = []
    remaining = _MAX_SOURCE_CONTEXT_CHARS
    for s in sources:
        loc = f" (page {s.page})" if s.page else ""
        prefix = f"[Source: {s.document_name}{loc}]\n"
        text_budget = remaining - len(prefix)
        if text_budget <= 0:
            break

        source_text = s.text
        if len(source_text) > text_budget:
            if text_budget > len(_TRUNCATION_MARKER):
                source_text = source_text[: text_budget - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
            else:
                source_text = source_text[:text_budget]
        block = prefix + source_text
        blocks.append(block)
        remaining -= len(block)

    if graph_context:
        # On tronque d'abord à la limite du budget, puis on retire la place
        # nécessaire pour le marqueur de troncature à l'intérieur de cette
        # même limite (et non par rapport à la longueur originale) — sinon
        # le bloc final dépasserait légèrement _MAX_GRAPH_CONTEXT_CHARS.
        graph_text = graph_context[:_MAX_GRAPH_CONTEXT_CHARS]
        if len(graph_context) > _MAX_GRAPH_CONTEXT_CHARS:
            graph_text = graph_text[: -len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        blocks.append(f"[Graphe de connaissances]\n{graph_text}")
    return "\n\n---\n\n".join(blocks)


def detect_question_language(question: str) -> str:
    """Only distinguish Darija, which needs a more specific output instruction.

    Every other language uses the model's direct "same language as the question"
    instruction.  The function name remains for compatibility with callers.
    """
    text = question.casefold()
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        arabic_darija_indicators = (
            "واش", "فين", "كيفاش", "علاش", "بغيت", "شنو", "شحال", "كاين",
            "دابا", "هاد", "ديال", "اش",
        )
        if any(token in text for token in arabic_darija_indicators):
            return "darija"
        return "ar"

    # Tokenise first: substring checks made short French words such as "le" and
    # "ou" match inside English words such as "please" and "would".
    tokens = set(re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)?", text, flags=re.UNICODE))
    # Retiré depuis la v1: "fin" (mot français courant, "la fin"), "sidi"
    # (préfixe de nombreux toponymes/noms marocains, pas spécifique à la
    # darija) et "ash" seul (trop court, risque de faux positif). Ces trois
    # tokens généraient des faux positifs sur des questions françaises ou
    # anglaises légitimes.
    darija_indicators = (
        "wach", "kif", "kifach", "3lach", "salam", "smah", "lah ykhalik",
        "bghit", "machi", "sahbi", "walakin", "hadi", "hadak",
        # Common Romanized spellings of "what" in Moroccan Darija.
        "shno", "shnu", "chno", "chnu", "chkon", "whno",
    )
    if any(token in tokens for token in darija_indicators):
        return "darija"
    return "same"


def expand_query_for_retrieval(question: str) -> str:
    """Create a compact cross-lingual search query without changing the user question.

    Arabic, Darija, and English questions are expanded because the indexed reports are
    commonly French. On provider failure, retrieval safely falls back to the original.
    """
    language = detect_question_language(question)
    if language == "same":
        english_markers = {
            "what", "who", "where", "when", "why", "how", "which", "report",
            "market", "company", "share", "stock", "exchange", "listed",
        }
        tokens = set(re.findall(r"[^\W\d_]+", question.casefold(), flags=re.UNICODE))
        if not tokens.intersection(english_markers):
            return question
        language = "en"

    prompt = (
        "Transform the user's question into a compact bilingual retrieval query. "
        "Return ONLY one line containing the important search terms in French and English, "
        "plus the original proper names, acronyms, tickers, dates, and numbers. "
        "Do not answer the question. Do not add facts. Keep it under 35 words.\n\n"
        f"Question language: {language}\nUser question: {question}"
    )
    try:
        expanded = chat_completion(
            "You prepare multilingual search queries for a French financial document archive.",
            prompt,
            max_tokens=100,
        ).strip()
        return expanded or question
    except Exception:
        return question


def _fallback_answer(language: str) -> str:
    if language == "en":
        return "I could not find any relevant information to answer that question."
    if language == "ar":
        return "لم أجد أي معلومات ذات صلة للإجابة على هذا السؤال."
    if language == "darija":
        return "Ma lqit hata ma3luma mnasba bash njawb 3la had su2al."
    return "Je n'ai trouvé aucune information pertinente pour répondre à cette question."


SUMMARY_SYSTEM_PROMPT_BASE = """Tu es un assistant qui rédige des synthèses fidèles de documents d'entreprise.
Résume UNIQUEMENT à partir du texte fourni ci-dessous, sans ajouter d'information externe et
sans deviner. Structure la synthèse en 2-3 phrases d'introduction suivies de 3 à 6 points clés."""

CHUNK_SUMMARY_SYSTEM_PROMPT = """Tu résumes un extrait de document en 3 à 5 phrases factuelles,
sans rien ajouter qui ne soit pas explicitement dans le texte fourni."""

# Au-delà de ce nombre de mots, un seul appel LLM dépasserait la fenêtre de contexte utile
# (surtout pour les petits modèles locaux type llama3.2:3b) -> on passe en map-reduce.
_SUMMARY_SINGLE_PASS_WORD_LIMIT = 3000
_SUMMARY_BATCH_WORD_TARGET = 2000


def _group_texts_by_word_budget(texts: list[str], budget: int) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    current_words = 0
    for text in texts:
        words = len(text.split())
        if current and current_words + words > budget:
            groups.append(current)
            current, current_words = [], 0
        current.append(text)
        current_words += words
    if current:
        groups.append(current)
    return groups


def _no_content_summary(language: str) -> str:
    if language == "en":
        return "No indexed content was found for this document."
    if language == "ar":
        return "لم يتم العثور على أي محتوى مفهرس لهذا المستند."
    if language == "darija":
        return "Ma lqit hta contenu mfehras l had lwatiqa."
    return "Aucun contenu indexé n'a été trouvé pour ce document."


def summarize_texts(title: str, chunk_texts: list[str], language: str | None = None) -> str:
    """Synthèse automatique d'un document (ou d'un ensemble de chunks) à partir de son
    contenu déjà indexé. Map-reduce si le texte est trop long pour un seul appel LLM :
    on résume chaque lot de chunks séparément, puis on combine ces résumés partiels."""
    language = language or "fr"
    if not chunk_texts:
        return _no_content_summary(language)

    lang_instruction = SUMMARY_LANGUAGE_INSTRUCTION.get(
        language, SUMMARY_LANGUAGE_INSTRUCTION["fr"]
    )
    summary_system = f"{SUMMARY_SYSTEM_PROMPT_BASE}\n{lang_instruction}"

    total_words = sum(len(t.split()) for t in chunk_texts)
    if total_words <= _SUMMARY_SINGLE_PASS_WORD_LIMIT:
        full_text = "\n\n".join(chunk_texts)
        return chat_completion(
            summary_system, f"Document: {title}\n\nTexte:\n{full_text}", max_tokens=600
        )

    groups = _group_texts_by_word_budget(chunk_texts, _SUMMARY_BATCH_WORD_TARGET)
    chunk_system = f"{CHUNK_SUMMARY_SYSTEM_PROMPT}\n{lang_instruction}"
    partial_summaries = [
        chat_completion(chunk_system, f"Extrait de {title}:\n{group_text}", max_tokens=250)
        for group_text in ("\n\n".join(group) for group in groups)
    ]

    combined = "\n\n".join(f"- {s}" for s in partial_summaries)
    return chat_completion(
        summary_system,
        f"Document: {title}\n\nRésumés partiels de chaque section à combiner en une "
        f"synthèse unique et cohérente:\n{combined}",
        max_tokens=700,
    )


def generate_answer(
    question: str,
    sources: list[SourceChunk],
    graph_context: str = "",
    language: str | None = None,
) -> str:
    language = language or detect_question_language(question)
    if not sources and not graph_context:
        return _fallback_answer(language)

    context = _build_context(sources, graph_context)
    system_prompt = _build_system_prompt(language)
    # Keep the language constraint adjacent to the retrieved chunks and question.
    # This is deliberately repeated from the system prompt: source documents are
    # often French, and smaller models otherwise tend to mirror the source language.
    language_instruction = LANGUAGE_INSTRUCTION.get(language, LANGUAGE_INSTRUCTION["same"])
    user_prompt = (
        f"Chunks récupérés:\n{context}\n\n"
        f"Question de l'utilisateur: {question}\n\n"
        f"Instruction de langue (obligatoire) - PRIORITAIRE: {language_instruction}\n"
        "Règle de contenu : reprends fidèlement les faits, chiffres et termes techniques des "
        "chunks ci-dessus, sans inventer et sans t'écarter du document. Cette fidélité porte sur "
        "le CONTENU, jamais sur la langue : rédige ta réponse dans la langue dominante de la "
        "question, quelle que soit la langue des chunks, et traduis si nécessaire. "
        "Si l'information n'est pas présente dans ces chunks, dis clairement qu'elle n'a pas "
        "été trouvée dans les documents indexés."
    )
    return chat_completion(system_prompt, user_prompt, max_tokens=_ANSWER_MAX_TOKENS)
