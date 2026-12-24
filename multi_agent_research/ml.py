"""Feature extraction and model-loading helpers for ML chunk ranking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_NAMES: tuple[str, ...] = (
    "query_coverage",
    "tfidf_cosine",
    "info_density",
    "norm_position",
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "should",
        "could",
        "have",
        "has",
        "had",
        "not",
        "but",
        "if",
        "about",
        "between",
        "over",
        "using",
        "used",
        "use",
        "more",
        "most",
        "also",
        "than",
        "such",
        "only",
        "each",
        "any",
        "all",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenization with optional stopword filtering."""
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS and len(tok) >= 2]
    return tokens


def compute_query_coverage(query: str, chunk_text: str) -> float:
    """Fraction of unique informative query tokens present in chunk_text."""
    q_tokens = set(tokenize(query, remove_stopwords=True))
    if not q_tokens:
        q_tokens = set(tokenize(query, remove_stopwords=False))
    if not q_tokens:
        return 0.0
    c_tokens = set(tokenize(chunk_text, remove_stopwords=False))
    if not c_tokens:
        return 0.0

    # Match exact token or lightweight prefix stem (e.g., "chunk" vs "chunking")
    hits = 0
    for q_tok in q_tokens:
        if q_tok in c_tokens:
            hits += 1
        elif len(q_tok) >= 4 and any(
            c_tok.startswith(q_tok[:4]) or q_tok.startswith(c_tok[:4])
            for c_tok in c_tokens
            if len(c_tok) >= 4
        ):
            hits += 0.75
    return _clamp01(hits / len(q_tokens))


def compute_info_density(chunk_text: str) -> float:
    """Normalized lexical richness combining uniqueness and minimal substance."""
    all_tokens = tokenize(chunk_text, remove_stopwords=False)
    if not all_tokens:
        return 0.0
    informative = [tok for tok in all_tokens if tok not in STOPWORDS and len(tok) >= 3]
    unique_informative = set(informative)
    lexical_ratio = len(unique_informative) / len(all_tokens)
    length_factor = min(1.0, len(all_tokens) / 25.0)
    return _clamp01(lexical_ratio * length_factor)


def compute_norm_position(position_index: int, total_chunks: int) -> float:
    """Normalized section position in [0.0, 1.0] (1.0 = lead section, 0.0 = end)."""
    if total_chunks <= 1:
        return 1.0
    idx = max(0, min(position_index, total_chunks - 1))
    return _clamp01(1.0 - (idx / (total_chunks - 1)))


def compute_tfidf_cosine(query: str, chunk_text: str) -> float:
    """Standalone TF-IDF cosine similarity for a single (query, chunk) pair."""
    if not query.strip() or not chunk_text.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform([query, chunk_text])
        score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
        return _clamp01(score)
    except ValueError:
        return 0.0


def extract_features(
    query: str,
    chunk_text: str,
    position_index: int = 0,
    total_chunks: int = 1,
    tfidf_cosine: float | None = None,
) -> dict[str, float]:
    """Extract the 4 normalized ranking features for a (query, chunk) pair."""
    cosine_val = (
        _clamp01(tfidf_cosine)
        if tfidf_cosine is not None
        else compute_tfidf_cosine(query, chunk_text)
    )
    return {
        "query_coverage": round(compute_query_coverage(query, chunk_text), 6),
        "tfidf_cosine": round(cosine_val, 6),
        "info_density": round(compute_info_density(chunk_text), 6),
        "norm_position": round(compute_norm_position(position_index, total_chunks), 6),
    }


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Convert feature dict into a numeric vector matching FEATURE_NAMES order."""
    return [float(features[name]) for name in FEATURE_NAMES]


def load_ranker(model_path: str | Path) -> Any:
    """Load a trained Scikit-Learn relevance scorer saved with joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Ranker model not found at: {path}")
    return joblib.load(path)


def predict_relevance_scores(model: Any, feature_vectors: Sequence[Sequence[float]]) -> list[float]:
    """Predict relevance probabilities in [0.0, 1.0] for a batch of feature vectors."""
    if not feature_vectors:
        return []
    X = np.asarray(feature_vectors, dtype=float)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return [_clamp01(float(p[1])) for p in probs]
    preds = model.predict(X)
    return [_clamp01(float(p)) for p in preds]
