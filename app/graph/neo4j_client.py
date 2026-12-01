"""
Module 2 de l'architecture : Knowledge Graph (Neo4j).
Connexion et primitives Cypher réutilisées par graph_ingest.py et graph_query.py.
"""
from app.config import settings

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        from neo4j import GraphDatabase

        # connection_timeout court : sans ça, le driver retente ~30s par défaut
        # avant d'abandonner, ce qui bloque longtemps chaque appelant (ex: la
        # boucle d'ingestion par document) quand Neo4j est simplement éteint.
        _driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            connection_timeout=5.0,
        )
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def run_query(query: str, **params) -> list[dict]:
    driver = get_driver()
    with driver.session() as session:
        result = session.run(query, **params)
        return [record.data() for record in result]


def is_available() -> bool:
    try:
        run_query("RETURN 1")
        return True
    except Exception:
        return False


def ensure_constraints() -> None:
    constraints = [
        "CREATE CONSTRAINT doc_name IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE",
        "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE",
        "CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
        "CREATE CONSTRAINT dept_name IF NOT EXISTS FOR (dep:Department) REQUIRE dep.name IS UNIQUE",
    ]
    for q in constraints:
        run_query(q)
