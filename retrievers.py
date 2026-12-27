import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "chunks.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60


def load_chunks(path=CHUNKS_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Run chunks.py first.")

    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"{path} must contain a non-empty list.")
    for record in chunks:
        if not isinstance(record, dict) or not all(
            isinstance(record.get(key), str) and record[key]
            for key in ("id", "source", "text")
        ):
            raise ValueError("Every chunk must contain non-empty id, source, and text.")
    return chunks


CHUNKS = load_chunks()
_model = None
_chunk_vectors = None
_bm25 = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts):
    return get_model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def get_chunk_vectors():
    global _chunk_vectors
    if _chunk_vectors is None:
        _chunk_vectors = embed([record["text"] for record in CHUNKS])
    return _chunk_vectors


def vector_ranking(question):
    question_vector = embed([question])[0]
    scores = get_chunk_vectors() @ question_vector
    return np.argsort(-scores, kind="stable").tolist()


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def get_bm25():
    global _bm25
    if _bm25 is None:
        _bm25 = BM25Okapi([tokenize(record["text"]) for record in CHUNKS])
    return _bm25


def keyword_ranking(question):
    scores = get_bm25().get_scores(tokenize(question))
    return np.argsort(-scores, kind="stable").tolist()


def retrieve(question, k=DEFAULT_TOP_K, rrf_k=DEFAULT_RRF_K):
    """Return the top-k chunks from vector and BM25 rankings fused with RRF."""
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    fused_scores = {}
    for ranking in (vector_ranking(question), keyword_ranking(question)):
        for rank, index in enumerate(ranking, start=1):
            fused_scores[index] = fused_scores.get(index, 0.0) + 1 / (rrf_k + rank)

    best_indices = sorted(
        fused_scores,
        key=lambda index: (-fused_scores[index], index),
    )[:k]
    return [CHUNKS[index] for index in best_indices]
