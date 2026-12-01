import pytest

import app.llm.client as llm_client
from app.llm.client import (
    _build_context,
    detect_question_language,
    generate_answer,
    verify_citations,
    summarize_texts,
    _group_texts_by_word_budget,
    expand_query_for_retrieval,
)


def test_daily_token_limit_is_not_retried(monkeypatch):
    calls = []

    class DailyLimitError(Exception):
        status_code = 429

        def __str__(self):
            return "Rate limit reached on tokens per day (TPD)"

    def failing_provider(*args, **kwargs):
        calls.append(1)
        raise DailyLimitError()

    monkeypatch.setattr(llm_client.time, "sleep", lambda _: (_ for _ in ()).throw(AssertionError()))

    with pytest.raises(llm_client.LLMProviderError, match="limite quotidienne"):
        llm_client._with_retry(failing_provider)

    assert len(calls) == 1
from app.models.schemas import SourceChunk


def _source(name, page=None):
    return SourceChunk(text="peu importe", document_name=name, page=page, score=0.9)


# --- detect_question_language ---


def test_non_darija_french_uses_same_language_instruction():
    assert detect_question_language("Quel est le rôle du conseil d'administration ?") == "same"


def test_non_darija_english_uses_same_language_instruction():
    assert detect_question_language("Who is the expert on this topic?") == "same"


def test_non_darija_arabic_uses_arabic_instruction():
    assert detect_question_language("من هو الخبير في هذا المجال؟") == "ar"


def test_detect_language_darija():
    assert detect_question_language("wach kayn chi wahed li khebir f had lmoujal") == "darija"


def test_detect_language_darija_common_romanized_spelling():
    assert detect_question_language("shno hiya ipo?") == "darija"


def test_detect_language_recognizes_whno_as_darija():
    assert detect_question_language("whno howa retour sur les faits marquants?") == "darija"


def test_non_darija_mixed_words_uses_same_language_instruction():
    assert detect_question_language("How would you explain this report?") == "same"


def test_detect_language_recognizes_darija_written_in_arabic_script():
    assert detect_question_language("واش كاين شي خبير فهاد المجال؟") == "darija"


def test_arabic_retrieval_query_is_expanded_without_answering(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        captured["user"] = user
        captured["max_tokens"] = max_tokens
        return "Bourse de Casablanca, présentation, marché financier marocain"

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    expanded = expand_query_for_retrieval("شنو هي بورصة الدار البيضاء؟")

    assert expanded.startswith("Bourse de Casablanca")
    assert "Do not answer the question" in captured["user"]
    assert captured["max_tokens"] == 100


def test_retrieval_expansion_falls_back_to_original_on_provider_failure(monkeypatch):
    def failing_chat_completion(system, user, max_tokens=None):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(llm_client, "chat_completion", failing_chat_completion)
    question = "What does the annual report say about the market?"

    assert expand_query_for_retrieval(question) == question


def test_detect_language_uses_same_language_fallback_when_unknown():
    assert detect_question_language("Qual é o resultado deste relatório?") == "same"


def test_generate_answer_uses_same_language_instruction_for_non_darija(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        return "Answer"

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    generate_answer("How would you explain this report?", [_source("report.pdf")])

    assert "exactly the same language as the user's question" in captured["system"]


def test_generate_answer_preserves_unknown_question_language(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        return "Resposta"

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    generate_answer("Qual é o resultado deste relatório?", [_source("report.pdf")])

    assert "exactly the same language as the user's question" in captured["system"]


def test_generate_answer_uses_concise_standard_rag_prompt(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        return "Short answer."

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    generate_answer("What is an IPO?", [_source("guide.pdf")])

    assert "Réponds en 1 à 5 phrases" in captured["system"]
    assert "Respecte exactement la langue de la question" in captured["system"]
    assert "Do not rephrase" in captured["system"]
    assert "Cite le nom du document source" not in captured["system"]


def test_generate_answer_explicitly_keeps_darija_when_sources_are_french(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        captured["user"] = user
        return "IPO hiya..."

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    generate_answer("shno hiya ipo?", [_source("rapport.pdf")])

    assert "بالدارجة المغربية فقط" in captured["system"]
    assert "ما تجاوبش بالفرنسية" in captured["system"]
    assert "Instruction de langue (obligatoire)" in captured["user"]
    assert "بالدارجة المغربية فقط" in captured["user"]


def test_generate_answer_limits_requested_output_tokens(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["max_tokens"] = max_tokens
        return "Answer"

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    generate_answer("What is this?", [_source("report.pdf")])

    assert captured["max_tokens"] == llm_client._ANSWER_MAX_TOKENS


def test_context_is_capped_to_the_configured_source_budget(monkeypatch):
    monkeypatch.setattr(llm_client, "_MAX_SOURCE_CONTEXT_CHARS", 100)
    sources = [SourceChunk(text="x" * 200, document_name="report.pdf", score=0.9)]

    context = _build_context(sources)

    assert len(context) <= 100
    assert "context truncated" in context


# --- verify_citations ---


def test_verify_citations_accepts_real_source_mentioned_in_answer():
    sources = [_source("rapport_annuel_2023.pdf"), _source("guide_investisseurs.pdf")]
    answer = "Selon rapport_annuel_2023.pdf, le résultat net a progressé de 5%."

    cited, unverifiable = verify_citations(answer, sources)

    assert [s.document_name for s in cited] == ["rapport_annuel_2023.pdf"]
    assert unverifiable == []


def test_verify_citations_flags_filename_not_among_retrieved_sources():
    sources = [_source("rapport_annuel_2023.pdf")]
    answer = "Voir plutôt document_invente.pdf pour plus de détails."

    cited, unverifiable = verify_citations(answer, sources)

    assert cited == []
    assert unverifiable == ["document_invente.pdf"]


def test_verify_citations_handles_answer_with_no_filename_mentions():
    sources = [_source("rapport_annuel_2023.pdf")]
    answer = "Le résultat net a progressé de 5% cette année."

    cited, unverifiable = verify_citations(answer, sources)

    assert cited == []
    assert unverifiable == []


# --- summarize_texts ---


def test_summarize_texts_returns_fallback_when_no_chunks():
    assert "Aucun contenu" in summarize_texts("doc.pdf", [], language="fr")


def test_summarize_texts_single_pass_for_short_document(monkeypatch):
    captured = {}

    def fake_chat_completion(system, user, max_tokens=None):
        captured["system"] = system
        captured["user"] = user
        return "Résumé court."

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)

    result = summarize_texts("doc.pdf", ["Un texte court."], language="fr")

    assert result == "Résumé court."
    assert "doc.pdf" in captured["user"]


def test_summarize_texts_uses_map_reduce_for_long_document(monkeypatch):
    calls = []

    def fake_chat_completion(system, user, max_tokens=None):
        calls.append(user)
        return f"résumé partiel {len(calls)}"

    monkeypatch.setattr(llm_client, "chat_completion", fake_chat_completion)
    monkeypatch.setattr(llm_client, "_SUMMARY_SINGLE_PASS_WORD_LIMIT", 50)
    monkeypatch.setattr(llm_client, "_SUMMARY_BATCH_WORD_TARGET", 20)

    long_chunks = [" ".join(f"mot{i}" for i in range(15)) for _ in range(5)]
    result = summarize_texts("doc.pdf", long_chunks, language="fr")

    # au moins un appel par lot + un appel final de combinaison
    assert len(calls) >= 3
    assert result.startswith("résumé partiel")


# --- _group_texts_by_word_budget ---


def test_group_texts_by_word_budget_respects_budget():
    texts = ["a b c", "d e f", "g h i j k"]  # 3, 3, 5 mots
    groups = _group_texts_by_word_budget(texts, budget=6)

    assert groups == [["a b c", "d e f"], ["g h i j k"]]


def test_group_texts_by_word_budget_single_group_when_under_budget():
    texts = ["a b", "c d"]
    assert _group_texts_by_word_budget(texts, budget=100) == [["a b", "c d"]]
