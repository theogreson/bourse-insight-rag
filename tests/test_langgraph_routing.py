import app.orchestration.langgraph_flow as flow
from app.orchestration.langgraph_flow import classify_node, _after_classify, _after_vector


def test_classify_routes_relational_questions_to_hybrid():
    state = {"question": "Qui est expert en finance d'entreprise ?"}
    assert classify_node(state) == {"route": "HYBRID"}


def test_classify_routes_factual_questions_to_vector():
    state = {"question": "Quelles sont les conditions d'introduction en bourse ?"}
    assert classify_node(state) == {"route": "VECTOR"}


def test_classify_is_case_insensitive():
    state = {"question": "QUI A ÉCRIT ce rapport ?"}
    assert classify_node(state) == {"route": "HYBRID"}


def test_classify_routes_arabic_relationship_questions_to_hybrid():
    state = {"question": "شكون هو الخبير فهاد المجال؟"}
    assert classify_node(state) == {"route": "HYBRID"}


def test_after_classify_maps_vector_route_to_vector_node():
    assert _after_classify({"route": "VECTOR"}) == "vector"


def test_after_classify_maps_hybrid_route_to_vector_node_first():
    # HYBRID passe d'abord par vector, puis par graph (voir _after_vector)
    assert _after_classify({"route": "HYBRID"}) == "vector"


def test_after_vector_routes_hybrid_to_graph():
    assert _after_vector({"route": "HYBRID"}) == "graph"


def test_after_vector_routes_plain_vector_straight_to_generate():
    assert _after_vector({"route": "VECTOR"}) == "generate"


def test_vector_node_uses_the_requested_number_of_sources(monkeypatch):
    captured = {}

    def fake_retrieve(question, top_k):
        captured["question"] = question
        captured["top_k"] = top_k
        return []

    monkeypatch.setattr(flow, "retrieve", fake_retrieve)

    assert flow.vector_node({"question": "test", "top_k": 2}) == {
        "vector_sources": [],
        "retrieval_question": "test",
    }
    assert captured == {"question": "test", "top_k": 2}


def test_vector_node_uses_expanded_query_for_multilingual_retrieval(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        flow,
        "retrieve",
        lambda question, top_k: captured.update(question=question, top_k=top_k) or [],
    )
    monkeypatch.setattr(
        "app.llm.client.expand_query_for_retrieval",
        lambda question: "Bourse de Casablanca marché financier",
    )

    result = flow.vector_node({"question": "شنو هي بورصة الدار البيضاء؟", "top_k": 3})

    assert result == {
        "vector_sources": [],
        "retrieval_question": "Bourse de Casablanca marché financier",
    }
    assert captured == {
        "question": "Bourse de Casablanca marché financier",
        "top_k": 3,
    }
