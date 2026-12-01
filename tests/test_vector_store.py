from app.retrieval.vector_store import _deterministic_id, document_exists


def test_deterministic_id_is_stable_for_same_input():
    id1 = _deterministic_id("rapport.pdf", 3)
    id2 = _deterministic_id("rapport.pdf", 3)
    assert id1 == id2


def test_deterministic_id_differs_by_document():
    assert _deterministic_id("a.pdf", 0) != _deterministic_id("b.pdf", 0)


def test_deterministic_id_differs_by_chunk_index():
    assert _deterministic_id("a.pdf", 0) != _deterministic_id("a.pdf", 1)


def test_deterministic_id_is_a_valid_uuid_string():
    import uuid

    result = _deterministic_id("a.pdf", 0)
    # ne doit pas lever d'exception
    uuid.UUID(result)


def test_document_exists_uses_a_single_filtered_scroll():
    class FakeClient:
        def __init__(self):
            self.kwargs = None

        def scroll(self, **kwargs):
            self.kwargs = kwargs
            return ([object()], None)

    client = FakeClient()

    assert document_exists(client, "rapport.pdf") is True
    assert client.kwargs["limit"] == 1
    assert client.kwargs["with_vectors"] is False
