import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from retrievers import retrieve


BASE_DIR = Path(__file__).parent
RESULTS_FILE = BASE_DIR / "results.csv"


def load_golden(path=BASE_DIR / "golden.json"):
    questions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("The golden set must be a non-empty JSON list.")
    for item in questions:
        if not all(key in item for key in ("question", "answer", "chunk_ids", "type")):
            raise ValueError("Each golden question needs question, answer, chunk_ids, and type.")
    return questions


def recall_at_k(retriever, golden, k=5, strict=False):
    if k < 1:
        raise ValueError("k must be at least 1.")

    answerable = [item for item in golden if item["chunk_ids"]]
    if not answerable:
        raise ValueError("The golden set has no answerable questions.")

    hits = 0
    misses = []
    by_type = defaultdict(lambda: [0, 0])
    for item in answerable:
        found = {chunk["id"] for chunk in retriever(item["question"], k=k)}
        expected = item["chunk_ids"]
        success = all if strict else any
        passed = success(chunk_id in found for chunk_id in expected)
        hits += passed
        by_type[item["type"]][0] += passed
        by_type[item["type"]][1] += 1
        if not passed:
            misses.append((item["question"], expected, sorted(found)))

    return hits / len(answerable), misses, dict(by_type), hits, len(answerable)


def append_result(path, k, total, answerable, hits, score):
    fields = (
        "date",
        "run",
        "retriever",
        "k",
        "golden_questions",
        "answerable_questions",
        "hits",
        "recall_at_k",
    )
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "date": date.today().isoformat(),
                "run": "Assignment 7 final",
                "retriever": "BM25 + vector RRF",
                "k": k,
                "golden_questions": total,
                "answerable_questions": answerable,
                "hits": hits,
                "recall_at_k": f"{score:.4f}",
            }
        )


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval recall@k.")
    parser.add_argument("--golden", default=str(BASE_DIR / "golden.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require every expected chunk for a question to be retrieved.",
    )
    parser.add_argument(
        "--results",
        default=str(RESULTS_FILE),
        help="CSV file to append this evaluation run to.",
    )
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")

    golden = load_golden(args.golden)
    refusal_count = sum(not item["chunk_ids"] for item in golden)
    score, misses, by_type, hits, answerable = recall_at_k(
        retrieve, golden, k=args.k, strict=args.strict
    )
    print(
        f"Golden set: {len(golden)} questions "
        f"({answerable} answerable, {refusal_count} must-refuse; "
        "refusals excluded from recall)"
    )
    print(f"BM25 + vector RRF: recall@{args.k} = {hits}/{answerable} ({score:.1%})")
    for question_type, (type_hits, count) in sorted(by_type.items()):
        print(f"  {question_type:<12} {type_hits}/{count}")
    for question, expected, found in misses:
        print(f"  MISS {question}\n    wanted {expected}\n    got    {found}")

    result_path = Path(args.results)
    append_result(result_path, args.k, len(golden), answerable, hits, score)
    print(f"Recorded run in {result_path}")


if __name__ == "__main__":
    main()
