from app.graph.graph_query import _significant_words, _match_entities_in_question


def test_significant_words_drops_short_words_and_stopwords():
    words = _significant_words("Qui est le responsable de la finance ?")
    assert "responsable" in words
    assert "finance" in words
    assert "de" not in words
    assert "la" not in words


def test_match_entities_matches_on_word_overlap_not_exact_substring():
    names = ["Finance d'entreprise", "Ahmed Benali", "Département Marketing"]

    matches = _match_entities_in_question("qui est expert en finance ?", names)

    assert "Finance d'entreprise" in matches


def test_match_entities_returns_empty_when_nothing_relevant():
    names = ["Finance d'entreprise", "Ahmed Benali"]

    matches = _match_entities_in_question("quel temps fait-il aujourd'hui", names)

    assert matches == []


def test_match_entities_respects_max_matches():
    names = [f"Topic {i}" for i in range(10)]

    matches = _match_entities_in_question("parle-moi de Topic 1 Topic 2 Topic 3", names, max_matches=2)

    assert len(matches) <= 2


def test_match_entities_tolerates_minor_variation_via_similarity_fallback():
    names = ["Conformité réglementaire"]

    # question ne contient aucun mot significatif en commun mot-pour-mot mais le nom
    # entier est très proche du segment de la question -> repli sur la similarité
    matches = _match_entities_in_question("Conformite reglementaire, c'est qui ?", names)

    assert matches == ["Conformité réglementaire"]
