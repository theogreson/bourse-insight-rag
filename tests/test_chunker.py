from app.ingestion.chunker import chunk_text, chunk_document
from app.ingestion.parser import ParsedDocument, ParsedPage


def test_chunk_text_empty_returns_no_chunks():
    assert chunk_text("", chunk_size=10, overlap=2) == []
    assert chunk_text("   ", chunk_size=10, overlap=2) == []


def test_chunk_text_shorter_than_chunk_size_returns_single_chunk():
    text = "un deux trois"
    assert chunk_text(text, chunk_size=10, overlap=2) == [text]


def test_chunk_text_splits_with_overlap():
    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=4, overlap=1)

    # premier chunk: w0..w3, second commence à w3 (overlap=1) etc.
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1].split()[0] == "w3"


def test_chunk_text_covers_every_word_at_least_once():
    words = [f"w{i}" for i in range(23)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=5, overlap=2)
    covered = set(" ".join(chunks).split())

    assert covered == set(words)


def test_chunk_document_preserves_page_numbers_and_indexes_sequentially():
    doc = ParsedDocument(
        document_name="rapport.pdf",
        pages=[
            ParsedPage(text="a b c d e", page=1),
            ParsedPage(text="f g h i j", page=2),
        ],
    )

    chunks = chunk_document(doc, chunk_size=3, overlap=0)

    assert [c.page for c in chunks] == [1, 1, 2, 2]
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert all(c.document_name == "rapport.pdf" for c in chunks)


def test_chunk_document_skips_empty_pages():
    doc = ParsedDocument(
        document_name="doc.pdf",
        pages=[ParsedPage(text="", page=1), ParsedPage(text="contenu réel", page=2)],
    )

    chunks = chunk_document(doc, chunk_size=10, overlap=0)

    assert len(chunks) == 1
    assert chunks[0].page == 2
