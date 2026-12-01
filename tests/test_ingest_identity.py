from pathlib import Path

from app.ingestion.ingest import _document_identity


def test_document_identity_uses_relative_path_for_nested_documents():
    root = Path("/tmp/documents")
    path = root / "team" / "report.pdf"

    assert _document_identity(path, root) == "team/report.pdf"
