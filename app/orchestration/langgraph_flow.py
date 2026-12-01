"""
Module 4 de l'architecture : LangGraph.
Implémente le pattern "router" (cf. décision ouverte dans l'architecture technique) :
1. classify   -> classe la question en VECTOR / HYBRID par mots-clés (pas d'appel LLM,
                 pour rester rapide — voir GRAPH_KEYWORDS ci-dessous)
2. vector     -> recherche vectorielle (Qdrant) si nécessaire
3. graph      -> recherche dans le graphe (Neo4j) si nécessaire
4. generate   -> génère la réponse finale à partir du contexte réuni. Le LLM répond
                 dans la langue de la question (avec une instruction Darija dédiée).

Flow:
  classify --(vector)--> vector --> generate
  classify --(hybrid)--> vector --> graph --> generate
"""
from typing import TypedDict
from langgraph.graph import StateGraph, END

from app.retrieval.retriever import retrieve
from app.llm.client import generate_answer
from app.models.schemas import SourceChunk


class RAGState(TypedDict, total=False):
    question: str
    original_question: str
    retrieval_question: str
    thread_id: str
    history_summary: str
    top_k: int
    route: str
    vector_sources: list[SourceChunk]
    graph_context: str
    answer: str
    unverifiable_citations: list[str]


GRAPH_KEYWORDS = (
    "qui est", "qui a", "qui sont", "expert", "expertise", "auteur", "écrit par",
    "département", "departement", "responsable de", "gère", "gere", "travaille",
    "who is", "who wrote", "expert on", "department", "manages",
    "من هو", "من هي", "من كتب", "خبير", "مسؤول", "قسم", "شكون",
)

def classify_node(state: RAGState) -> RAGState:
    """
    Classification par mots-clés d'abord (instantané, pas d'appel LLM) — ne tombe
    sur un appel LLM que pour les cas vraiment ambigus, ce qui divise par ~2 le
    temps de réponse pour la majorité des questions factuelles.
    """
    question_lower = f"{state['question']} {state.get('retrieval_question', '')}".lower()
    if any(kw in question_lower for kw in GRAPH_KEYWORDS):
        return {"route": "HYBRID"}  # graphe + vecteur, au cas où le graphe soit encore peu peuplé
    # pas de mot-clé relationnel détecté -> traité comme VECTOR directement,
    # sans appel LLM supplémentaire (évite un aller-retour Ollama superflu)
    return {"route": "VECTOR"}


def summarize_history_node(state: RAGState) -> RAGState:
    from app.llm.memory import summarize_history, rewrite_query_with_history

    thread_id = state.get("thread_id", "")
    if not thread_id:
        return {"history_summary": ""}
    summary = summarize_history(thread_id)
    rewritten = rewrite_query_with_history(thread_id, state["question"])
    return {"history_summary": summary, "question": rewritten}


def vector_node(state: RAGState) -> RAGState:
    from app.llm.client import expand_query_for_retrieval

    retrieval_question = state.get("retrieval_question") or expand_query_for_retrieval(
        state["question"]
    )
    sources = retrieve(retrieval_question, top_k=state.get("top_k", 5))
    return {"vector_sources": sources, "retrieval_question": retrieval_question}


def graph_node(state: RAGState) -> RAGState:
    try:
        from app.graph.graph_query import search_graph_for_question

        context = search_graph_for_question(
            state.get("retrieval_question") or state["question"]
        )
    except Exception:
        context = ""  # Neo4j indisponible -> on continue sans bloquer la réponse
    return {"graph_context": context}


def generate_node(state: RAGState) -> RAGState:
    from app.llm.client import verify_citations

    sources = state.get("vector_sources", [])
    graph_context = state.get("graph_context", "")
    answer = generate_answer(state["question"], sources, graph_context)

    # Ne fait pas confiance aux noms de documents cités dans le texte généré : on
    # recoupe avec les sources réellement récupérées avant de les marquer "cited".
    cited_sources, unverifiable = verify_citations(answer, sources)
    cited_names = {s.document_name for s in cited_sources}
    marked_sources = [
        s.model_copy(update={"cited": s.document_name in cited_names}) for s in sources
    ]
    return {"answer": answer, "vector_sources": marked_sources, "unverifiable_citations": unverifiable}


def _after_classify(state: RAGState) -> str:
    return {"VECTOR": "vector", "GRAPH": "graph", "HYBRID": "vector"}[state["route"]]


def _after_vector(state: RAGState) -> str:
    return "graph" if state["route"] == "HYBRID" else "generate"


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("summarize_history", summarize_history_node)
    graph.add_node("classify", classify_node)
    graph.add_node("vector", vector_node)
    graph.add_node("graph", graph_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("summarize_history")
    graph.add_edge("summarize_history", "classify")
    graph.add_conditional_edges("classify", _after_classify, {"vector": "vector", "graph": "graph"})
    graph.add_conditional_edges("vector", _after_vector, {"graph": "graph", "generate": "generate"})
    graph.add_edge("graph", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


_compiled_graph = None


def run_rag_pipeline(question: str, top_k: int = 5, thread_id: str = "") -> dict:
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_rag_graph()

    result = _compiled_graph.invoke({
        "question": question,
        "original_question": question,
        "top_k": top_k,
        "thread_id": thread_id,
    })
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("vector_sources", []),
        "route": result.get("route", "VECTOR").lower(),
        "unverifiable_citations": result.get("unverifiable_citations", []),
        "thread_id": thread_id,
    }
