from app.graph.extractor import _sample_excerpts, _merge_extractions


def test_sample_excerpts_returns_whole_text_when_short():
    text = "Un texte court."
    assert _sample_excerpts(text, excerpt_size=100, max_excerpts=3) == [text]


def test_sample_excerpts_returns_empty_for_blank_text():
    assert _sample_excerpts("   ") == []


def test_sample_excerpts_spreads_across_document_when_long():
    text = "x" * 10000

    excerpts = _sample_excerpts(text, excerpt_size=3000, max_excerpts=3)

    assert len(excerpts) == 3
    # le dernier extrait doit couvrir la fin du document, pas seulement le début
    assert text[-1] in excerpts[-1]


def test_sample_excerpts_default_covers_beginning_and_end_only():
    text = "a" * 5000 + "b" * 5000  # début distinct de la fin

    excerpts = _sample_excerpts(text, excerpt_size=3000)  # max_excerpts par défaut (2)

    assert len(excerpts) == 2
    assert excerpts[0].startswith("a")
    assert excerpts[-1].endswith("b")


def test_merge_extractions_deduplicates_entities_case_insensitively():
    results = [
        {"entities": [{"name": "Ahmed", "type": "Person"}], "relations": []},
        {"entities": [{"name": "ahmed", "type": "Person"}, {"name": "Sara", "type": "Person"}], "relations": []},
    ]

    merged = _merge_extractions(results)

    names = {e["name"].lower() for e in merged["entities"]}
    assert names == {"ahmed", "sara"}
    assert len(merged["entities"]) == 2


def test_merge_extractions_deduplicates_relations():
    results = [
        {"entities": [], "relations": [{"from": "Ahmed", "to": "Finance", "type": "EXPERT_ON"}]},
        {"entities": [], "relations": [{"from": "ahmed", "to": "finance", "type": "EXPERT_ON"}]},
    ]

    merged = _merge_extractions(results)

    assert len(merged["relations"]) == 1


def test_merge_extractions_ignores_relations_missing_endpoints():
    results = [{"entities": [], "relations": [{"from": "", "to": "Finance", "type": "EXPERT_ON"}]}]

    merged = _merge_extractions(results)

    assert merged["relations"] == []
