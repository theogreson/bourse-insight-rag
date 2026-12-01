import app.ingestion.reset_index as reset_index


def test_reset_collection_clears_ingestion_log(monkeypatch, tmp_path):
    class FakeClient:
        def get_collections(self):
            return type("Collections", (), {"collections": []})()

    log_path = tmp_path / "ingestion_log.json"
    log_path.write_text('{"old.pdf": {"status": "indexed"}}', encoding="utf-8")

    monkeypatch.setattr(reset_index, "get_client", lambda: FakeClient())
    monkeypatch.setattr(reset_index, "ensure_collection", lambda client: None)
    monkeypatch.setattr(reset_index, "INGESTION_LOG_PATH", log_path)

    reset_index.reset_collection()

    assert log_path.read_text(encoding="utf-8") == "{}\n"
