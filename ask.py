import argparse
import json

from llm import (
    MODEL,
    answer_question_with_usage,
    estimate_cost_usd,
)
from retrievers import DEFAULT_TOP_K, retrieve


def format_response(answer, hits, usage):
    chunks_by_id = {chunk["id"]: chunk for chunk in hits}
    citations = [
        {
            "chunk_id": chunk_id,
            "source": chunks_by_id[chunk_id]["source"],
            "quote": chunks_by_id[chunk_id]["text"],
        }
        for chunk_id in answer.citations
    ]
    return {
        "answer": answer.answer,
        "citations": citations,
        "model": MODEL,
        "usage": (
            {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "estimated_cost_usd": estimate_cost_usd(usage),
            }
            if usage is not None
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ask a question about the University of Peshawar documents."
    )
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--json", action="store_true", help="Print structured JSON.")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")

    question = args.question or input("Question: ").strip()
    if not question:
        parser.error("A non-empty question is required.")

    hits = retrieve(question, k=args.k)
    try:
        answer, usage = answer_question_with_usage(question, hits)
    except RuntimeError as exc:
        parser.exit(2, f"Error: {exc}\n")

    response = format_response(answer, hits, usage)
    if args.json:
        print(json.dumps(response, indent=2, ensure_ascii=False))
        return

    print(f"\n{response['answer']}")
    for citation in response["citations"]:
        print(f"\n[{citation['chunk_id']}]")
        print(citation["quote"])
    if response["usage"] is None:
        print(f"\nModel: {MODEL}; token usage was not returned by the API.")
    else:
        usage = response["usage"]
        print(
            f"\nModel: {MODEL}; tokens: {usage['input_tokens']} input + "
            f"{usage['output_tokens']} output; estimated cost: "
            f"${usage['estimated_cost_usd']:.8f}"
        )


if __name__ == "__main__":
    main()
