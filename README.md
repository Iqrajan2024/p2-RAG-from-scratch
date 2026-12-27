# University of Peshawar document Q&A

## Project overview

University applicants and students need one place to find reliable answers in
official University of Peshawar material. This project searches the university
PDFs, answers from retrieved text only, and cites the exact source chunk. If
the documents do not support an answer, it returns **"I don't know."**

The command-line interface is `ask.py`. It prints the answer, each cited
chunk's ID and exact text, and the model's token usage and estimated cost.

## Demo

**Video:** https://www.loom.com/share/a87e07c8a32943b48bdfdfd1e2d92df2


## Evaluation

`golden.json` has 20 questions: 17 answerable and three that must be refused.
Recall@5 is the fraction of answerable questions for which at least one
expected chunk appears in the top five. Refusal questions are excluded from
retrieval recall.

| Run | Retriever | Recall@5 |
| --- | --- | ---: |
| Assignment 5 baseline | Vector-only | 15/17 (88.2%) |
| Assignment 6 best | Vector + BM25, RRF | 16/17 (94.1%) |
| Assignment 7 final | Vector + BM25, RRF | 16/17 (94.1%) |



## Cost per answer

The following run measured ten answerable questions with `gemini-3.5-flash-lite`
and `k=5`. Token counts come from the Gemini API responses; costs are estimates
based on the configured per-token rates, not character-count estimates.

| Question | Input tokens | Output tokens | Estimated cost (USD) |
| ---: | ---: | ---: | ---: |
| 1 | 1,015 | 72 | $0.00048450 |
| 2 | 1,791 | 104 | $0.00079730 |
| 3 | 969 | 66 | $0.00045570 |
| 4 | 992 | 60 | $0.00044760 |
| 5 | 1,099 | 63 | $0.00048720 |
| 6 | 957 | 66 | $0.00045210 |
| 7 | 1,088 | 175 | $0.00076390 |
| 8 | 928 | 21 | $0.00033090 |
| 9 | 1,136 | 92 | $0.00057080 |
| 10 | 1,126 | 61 | $0.00049030 |
| **Total / mean per answer** | **11,101** | **780** | **$0.00528030 / $0.00052803** |

The mean is the total estimated cost divided by ten: about **$0.53 per 1,000
answers** at this usage and pricing.

For the default `gemini-3.5-flash-lite` model, the standard paid-tier rates used
by the estimator are $0.30 per million input tokens and $2.50 per million
output tokens. Check the
[official pricing page](https://ai.google.dev/gemini-api/docs/pricing) before
using a different model or tier.

## Architecture

```mermaid
flowchart LR
    PDFs[11 source PDFs] --> Extract[pypdf page extraction]
    Extract --> Chunk[800-character chunks<br/>150-character overlap]
    Chunk --> Store[chunks.json]
    Question[Question] --> Rank[Vector + BM25 ranking]
    Store --> Rank
    Rank --> RRF[Reciprocal Rank Fusion<br/>top 5, RRF k=60]
    RRF --> Context[Retrieved chunk IDs and text]
    Context --> Gemini[Gemini structured answer]
    Question --> Gemini
    Gemini --> Validate[Validate citation IDs]
    Validate --> Output[Answer, exact citations, or refusal]
```

## Engineering decisions

- **Documents and extraction:** 11 actual University of Peshawar PDF files in
  [`docs/`](./docs/). `pypdf` extracts each page; the checked corpus has
  extractable text on every page. The extractor skips empty pages and does not
  claim OCR support for image-only scans.
- **Chunker:** 800 characters with 150 characters of overlap. Chunk IDs include the PDF page and within-page chunk number, so
  citations point to the exact retrieved text.
- **Retriever:** Sentence Transformers `all-MiniLM-L6-v2` for normalized
  cosine ranking, BM25 for exact terms and identifiers, and Reciprocal Rank
  Fusion (`RRF k=60`) to combine their rankings. The interface returns the top `k=5`.
- **Answer and refusal:** Gemini returns a structured answer and chunk-ID
  citations. A non-refusal answer with no citation, a duplicate citation, or a
  citation outside the retrieved top five is rejected. The model is instructed
  to answer exactly `I don't know.` with no citations when the context is
  insufficient.
- **Evaluation:** `eval.py` evaluates only retrieval and records each run in
  `results.csv`.
## Repository layout

```text
docs/                 Source PDFs
chunks.py             PDF extraction and boundary-aware chunking
chunks.json           Chunk IDs, source pages, and extracted text
retrievers.py         Vector + BM25 RRF retriever
golden.json           20 labeled evaluation questions
eval.py               Recall@k evaluation and run logging
ask.py                Cited-answer command-line interface
llm.py                Structured Gemini answers and token-cost calculation
measure_cost.py       Ten-question API cost measurement
results.csv           Historical and final retrieval runs
```

## Setup and use

Requirements: Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/Iqrajan2024/p2-RAG-from-scratch.git
cd p2-RAG-from-scratch
uv sync
Copy-Item .env.example .env
```

Add a Gemini API key to `.env` before using answer generation. 

Regenerate the checked-in chunk file and run the evaluation:

```powershell
uv run python chunks.py
uv run python eval.py --golden golden.json --k 5
```

Ask a question, optionally requesting JSON output:

```powershell
uv run python ask.py "What is the minimum marks requirement for admission to the BS English program?"
uv run python ask.py --json "What is the foreign verification fee for a degree or DMC?"
```

Measure the paid-tier average over ten questions after configuring the API key:

```powershell
uv run python measure_cost.py --n 10 --k 5
```
