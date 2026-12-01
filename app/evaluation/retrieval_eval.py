"""Reproducible page-level retrieval benchmark for the indexed document corpus.

This benchmark is intentionally provider-independent. It measures whether the
retriever returns the gold document/page and whether answer anchors occur in
the returned context. It does not claim to measure LLM faithfulness or answer
relevance; those require a configured provider and an annotated RAGAS run.

Run:
    python -m app.evaluation.retrieval_eval data/evaluation/gold_questions.jsonl
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import settings
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import ParsedDocument, ParsedPage, parse_file

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "what", "were", "of", "in", "on",
    "and", "or", "to", "from", "le", "la", "les", "un", "une", "des", "de",
    "du", "et", "ou", "pour", "dans", "sur", "quel", "quelle", "est", "en",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char)).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", text)).strip()


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(_normalize(text)) if token not in _STOPWORDS]


def _load_chunks(documents_dir: Path, native_text_only: bool = True) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(documents_dir.rglob("*")):
        if not path.is_file():
            continue
        if native_text_only and path.suffix.casefold() == ".pdf":
            import fitz

            pages = [
                ParsedPage(text=page.get_text().strip(), page=page_number)
                for page_number, page in enumerate(fitz.open(path), start=1)
                if page.get_text().strip()
            ]
            parsed = ParsedDocument(document_name=path.name, pages=pages)
        else:
            parsed = parse_file(path)
        if parsed is None:
            continue
        parsed.document_name = path.relative_to(documents_dir).as_posix()
        for chunk in chunk_document(parsed, settings.chunk_size, settings.chunk_overlap):
            chunks.append({
                "document_name": chunk.document_name,
                "page": chunk.page,
                "text": chunk.text,
            })
    return chunks


def evaluate_dataset(
    dataset_path: str,
    documents_dir: str | None = None,
    top_k: int = 5,
    native_text_only: bool = True,
) -> dict:
    rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = _load_chunks(Path(documents_dir or settings.documents_dir), native_text_only=native_text_only)
    tokenized = [_tokenize(chunk["text"]) for chunk in chunks]
    index = BM25Okapi(tokenized)

    results = []
    for row in rows:
        scores = index.get_scores(_tokenize(row["question"]))
        ranked_indexes = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        ranked = [chunks[i] for i in ranked_indexes]
        gold_document = row.get("gold_document")
        gold_pages = set(row.get("gold_pages", []))
        document_ranks = [
            rank for rank, chunk in enumerate(ranked, start=1)
            if gold_document and chunk["document_name"] == gold_document
        ]
        page_hit = any(
            chunk["document_name"] == gold_document and chunk["page"] in gold_pages
            for chunk in ranked
        ) if gold_document else False
        context = _normalize("\n".join(chunk["text"] for chunk in ranked))
        anchors = [_normalize(anchor) for anchor in row.get("answer_anchors", [])]
        anchor_support = bool(anchors) and all(anchor in context for anchor in anchors)
        results.append({
            "id": row["id"],
            "must_refuse": row.get("must_refuse", False),
            "top_documents": [chunk["document_name"] for chunk in ranked],
            "top_pages": [chunk["page"] for chunk in ranked],
            "document_hit_at_1": bool(document_ranks and document_ranks[0] == 1),
            "document_hit_at_k": bool(document_ranks),
            "page_hit_at_k": page_hit,
            "reciprocal_rank": 1 / document_ranks[0] if document_ranks else 0.0,
            "answer_anchor_support_at_k": anchor_support,
            "negative_has_no_gold_document": gold_document is None and not document_ranks,
        })

    answerable = [result for result in results if not result["must_refuse"]]
    negatives = [result for result in results if result["must_refuse"]]

    def mean(key: str, rows_to_average: list[dict]) -> float:
        return round(sum(row[key] for row in rows_to_average) / len(rows_to_average), 4) if rows_to_average else 0.0

    return {
        "dataset": str(dataset_path),
        "documents_dir": str(documents_dir or settings.documents_dir),
        "documents_loaded": len({chunk["document_name"] for chunk in chunks}),
        "chunks_loaded": len(chunks),
        "top_k": top_k,
        "native_text_only": native_text_only,
        "questions": len(rows),
        "answerable_questions": len(answerable),
        "negative_questions": len(negatives),
        "metrics": {
            "document_hit_at_1": mean("document_hit_at_1", answerable),
            "document_hit_at_k": mean("document_hit_at_k", answerable),
            "page_hit_at_k": mean("page_hit_at_k", answerable),
            "mrr": mean("reciprocal_rank", answerable),
            "answer_anchor_support_at_k": mean("answer_anchor_support_at_k", answerable),
            "negative_no_gold_document_at_k": mean("negative_has_no_gold_document", negatives),
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the page-level retrieval benchmark")
    parser.add_argument("dataset")
    parser.add_argument("--documents-dir", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--include-ocr", action="store_true", help="Use the full parser, including OCR")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = evaluate_dataset(args.dataset, args.documents_dir, args.top_k, native_text_only=not args.include_ocr)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    print(serialized)
    if args.output:
        Path(args.output).write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
