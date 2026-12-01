"""
Alimente le graphe Neo4j à partir d'un document déjà parsé : crée le nœud Document,
extrait entités/relations via le LLM, les insère dans le graphe et les relie au document.

Types d'entités autorisés dans extractor.py : Person, Department, Topic — on les
valide ici (liste blanche) avant de construire une requête Cypher, pour éviter
d'interpoler n'importe quel label venu du LLM.
"""
from app.graph.neo4j_client import run_query, ensure_constraints

ALLOWED_LABELS = {"Person", "Department", "Topic"}
ALLOWED_RELATIONS = {"WORKS_IN", "EXPERT_ON", "WRITTEN_BY", "MANAGES", "RELATES_TO"}


def clear_graph() -> None:
    run_query("MATCH (n) DETACH DELETE n")


def clear_document_graph(document_name: str) -> None:
    run_query("MATCH (d:Document {name: $name}) DETACH DELETE d", name=document_name)
    run_query(
        "MATCH (n) WHERE n:Person OR n:Topic OR n:Department OR n:Document WITH n WHERE SIZE((n)-->()) = 0 AND SIZE((n)<--()) = 0 DELETE n"
    )


def upsert_document_node(document_name: str) -> None:
    run_query("MERGE (d:Document {name: $name})", name=document_name)


def upsert_entities(document_name: str, entities: list[dict]) -> int:
    count = 0
    for e in entities:
        name = (e.get("name") or "").strip()
        label = e.get("type", "")
        if not name or label not in ALLOWED_LABELS:
            continue
        run_query(f"MERGE (n:{label} {{name: $name}})", name=name)
        run_query(
            "MATCH (d:Document {name: $doc}), (n {name: $name}) MERGE (d)-[:MENTIONS]->(n)",
            doc=document_name,
            name=name,
        )
        count += 1
    return count


def upsert_relations(relations: list[dict]) -> int:
    count = 0
    for r in relations:
        from_name = (r.get("from") or "").strip()
        to_name = (r.get("to") or "").strip()
        rel_type = r.get("type", "")
        if not from_name or not to_name or rel_type not in ALLOWED_RELATIONS:
            continue
        run_query(
            f"MATCH (a {{name: $from_name}}), (b {{name: $to_name}}) "
            f"MERGE (a)-[:{rel_type}]->(b)",
            from_name=from_name,
            to_name=to_name,
        )
        count += 1
    return count


def ingest_document_into_graph(document_name: str, full_text: str) -> dict:
    from app.graph.extractor import extract_entities_relations

    ensure_constraints()
    upsert_document_node(document_name)

    data = extract_entities_relations(full_text)
    entities_added = upsert_entities(document_name, data["entities"])
    relations_added = upsert_relations(data["relations"])

    return {"entities_added": entities_added, "relations_added": relations_added}
