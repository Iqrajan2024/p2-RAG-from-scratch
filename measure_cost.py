import argparse
import csv
from datetime import date
from pathlib import Path

from eval import load_golden
from llm import MODEL, answer_question_with_usage, estimate_cost_usd
from retrievers import DEFAULT_TOP_K, retrieve


BASE_DIR = Path(__file__).parent
COST_RESULTS_FILE = BASE_DIR / "cost_runs.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Measure mean Gemini token cost on ten golden questions."
    )
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--results", default=str(COST_RESULTS_FILE))
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.k < 1:
        parser.error("--k must be at least 1")

    questions = [item for item in load_golden() if item["chunk_ids"]][: args.n]
    if len(questions) != args.n:
        parser.error(
            f"Requested {args.n} answerable questions, found only {len(questions)}."
        )

    costs = []
    input_tokens = 0
    output_tokens = 0
    for index, item in enumerate(questions, start=1):
        hits = retrieve(item["question"], k=args.k)
        _, usage = answer_question_with_usage(item["question"], hits)
        if usage is None:
            raise RuntimeError(
                "The API returned no token usage; cost cannot be measured."
            )
        cost = estimate_cost_usd(usage)
        costs.append(cost)
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        print(
            f"{index:02}/{args.n}: {usage.input_tokens} input + "
            f"{usage.output_tokens} output tokens = ${cost:.8f}"
        )

    mean_cost = sum(costs) / len(costs)
    result_path = Path(args.results)
    fields = (
        "date",
        "model",
        "questions",
        "k",
        "input_tokens",
        "output_tokens",
        "total_cost_usd",
        "mean_cost_per_answer_usd",
    )
    new_file = not result_path.exists()
    with result_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "date": date.today().isoformat(),
                "model": MODEL,
                "questions": len(questions),
                "k": args.k,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_cost_usd": f"{sum(costs):.8f}",
                "mean_cost_per_answer_usd": f"{mean_cost:.8f}",
            }
        )
    print(f"Mean cost per answer over {len(questions)} questions: ${mean_cost:.8f}")
    print(f"Recorded cost run in {result_path}")


if __name__ == "__main__":
    main()
