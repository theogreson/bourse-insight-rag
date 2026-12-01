"""RAGAS evaluation for JSONL datasets produced by the RAG pipeline.

Each input row must contain: question, answer, contexts, and ground_truth.
Run with: python -m app.evaluation.ragas_eval path/to/dataset.jsonl
"""
import argparse
import json
from pathlib import Path


def load_dataset(path: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not all(key in row for key in ("question", "answer", "contexts", "ground_truth")):
                raise ValueError("Each RAGAS row needs question, answer, contexts, and ground_truth")
            rows.append(row)
    return rows


def evaluate_file(path: str):
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import Faithfulness
    try:
        from ragas.metrics import AnswerRelevancy, ContextPrecision
    except ImportError:
        from ragas.metrics import AnswerRelevance, ContextPrecision
        AnswerRelevancy = AnswerRelevance

    dataset = EvaluationDataset.from_list(load_dataset(path))
    metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision()]
    return evaluate(dataset=dataset, metrics=metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG answers with RAGAS")
    parser.add_argument("dataset", help="JSONL file with question, answer, contexts, ground_truth")
    args = parser.parse_args()
    result = evaluate_file(args.dataset)
    print(result)


if __name__ == "__main__":
    main()
