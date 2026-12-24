"""Markdown section chunker and ML-scored hybrid retriever with exact citations."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml import extract_features, features_to_vector, predict_relevance_scores

_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class DocumentChunk:
    """Represents one cited Markdown section extracted from data/docs/."""

    chunk_id: str
    filename: str
    doc_title: str
    section: str
    citation: str
    content: str
    position_index: int
    total_chunks: int

    @property
    def indexed_text(self) -> str:
        """Combined text used for lexical similarity and feature scoring."""
        return f"{self.doc_title} {self.section} {self.content}".strip()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "section"


def make_citation(filename: str, section: str) -> str:
    """Format exact citation string: [filename.md § Section]."""
    return f"[{filename} § {section}]"


def _make_excerpt(text: str, max_chars: int = 320) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = cleaned.rfind(". ", 0, max_chars)
    if cutoff > max_chars // 2:
        return cleaned[: cutoff + 1]
    return cleaned[: max_chars - 3].rstrip() + "..."


def parse_markdown_chunks(file_path: Path) -> list[DocumentChunk]:
    """Split a Markdown file into chunks strictly along ## section headers."""
    raw = file_path.read_text(encoding="utf-8")
    filename = file_path.name
    h1_match = _H1_RE.search(raw)
    doc_title = h1_match.group(1).strip() if h1_match else file_path.stem.replace("_", " ").title()

    matches = list(_H2_RE.finditer(raw))
    raw_sections: list[tuple[str, str]] = []

    if not matches:
        body = _H1_RE.sub("", raw).strip()
        if body:
            raw_sections.append(("Overview", body))
    else:
        for i, match in enumerate(matches):
            section_title = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            body = raw[start:end].strip()
            if body:
                raw_sections.append((section_title, body))

    total = len(raw_sections)
    chunks: list[DocumentChunk] = []
    for idx, (section_title, body) in enumerate(raw_sections):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{filename}#{_slugify(section_title)}",
                filename=filename,
                doc_title=doc_title,
                section=section_title,
                citation=make_citation(filename, section_title),
                content=body,
                position_index=idx,
                total_chunks=total,
            )
        )
    return chunks


class MarkdownRetriever:
    """Loads local Markdown docs and performs ML-scored hybrid retrieval."""

    def __init__(self, docs_dir: str | Path, model: Any = None) -> None:
        self.docs_dir = Path(docs_dir)
        self.model = model
        self.chunks: list[DocumentChunk] = []
        self.doc_summaries: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._chunk_matrix: Any = None
        self.reload()

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    def set_model(self, model: Any) -> None:
        self.model = model

    def reload(self) -> int:
        """Load all .md files from docs_dir, chunk by ## headings, and fit TF-IDF."""
        self.chunks = []
        self.doc_summaries = []
        if not self.docs_dir.exists():
            self._vectorizer = None
            self._chunk_matrix = None
            return 0

        for md_path in sorted(self.docs_dir.glob("*.md")):
            file_chunks = parse_markdown_chunks(md_path)
            self.chunks.extend(file_chunks)
            self.doc_summaries.append(
                {
                    "filename": md_path.name,
                    "title": file_chunks[0].doc_title if file_chunks else md_path.stem,
                    "chunk_count": len(file_chunks),
                    "sections": [c.section for c in file_chunks],
                }
            )

        if self.chunks:
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            corpus = [c.indexed_text for c in self.chunks]
            self._chunk_matrix = self._vectorizer.fit_transform(corpus)
        else:
            self._vectorizer = None
            self._chunk_matrix = None
        return len(self.chunks)

    def _compute_corpus_cosines(self, query: str) -> list[float]:
        if not self.chunks or self._vectorizer is None or self._chunk_matrix is None:
            return []
        if not query.strip():
            return [0.0] * len(self.chunks)
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._chunk_matrix)[0]
        return [float(np.clip(s, 0.0, 1.0)) for s in sims]

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve, ML-score, deduplicate, and return top-K cited chunks."""
        clean_query = (query or "").strip()
        if not clean_query or not self.chunks or top_k <= 0:
            return []

        cosines = self._compute_corpus_cosines(clean_query)
        feature_dicts: list[dict[str, float]] = []
        feature_vectors: list[list[float]] = []

        for chunk, cos_sim in zip(self.chunks, cosines):
            feats = extract_features(
                query=clean_query,
                chunk_text=chunk.indexed_text,
                position_index=chunk.position_index,
                total_chunks=chunk.total_chunks,
                tfidf_cosine=cos_sim,
            )
            feature_dicts.append(feats)
            feature_vectors.append(features_to_vector(feats))

        if self.model is not None:
            ml_scores = predict_relevance_scores(self.model, feature_vectors)
        else:
            # Graceful fallback if model artifact is missing
            ml_scores = [
                float(
                    np.clip(
                        0.45 * f["query_coverage"]
                        + 0.35 * f["tfidf_cosine"]
                        + 0.15 * f["info_density"]
                        + 0.05 * f["norm_position"],
                        0.0,
                        1.0,
                    )
                )
                for f in feature_dicts
            ]

        scored: list[dict[str, Any]] = []
        for chunk, feats, ml_score in zip(self.chunks, feature_dicts, ml_scores):
            hybrid_score = float(np.clip(0.85 * ml_score + 0.15 * feats["tfidf_cosine"], 0.0, 1.0))
            scored.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "doc_title": chunk.doc_title,
                    "section": chunk.section,
                    "citation": chunk.citation,
                    "content": chunk.content,
                    "excerpt": _make_excerpt(chunk.content),
                    "score": round(hybrid_score, 4),
                    "ml_score": round(ml_score, 4),
                    "features": {k: round(v, 4) for k, v in feats.items()},
                    "position_index": chunk.position_index,
                    "total_chunks": chunk.total_chunks,
                }
            )

        scored.sort(
            key=lambda item: (
                item["score"],
                item["ml_score"],
                item["features"]["tfidf_cosine"],
                item["features"]["query_coverage"],
            ),
            reverse=True,
        )

        # Deduplicate by citation key and normalized content fingerprint
        deduped: list[dict[str, Any]] = []
        seen_citations: set[str] = set()
        seen_hashes: set[str] = set()
        for item in scored:
            norm_text = re.sub(r"\s+", " ", item["content"].lower()).strip()[:240]
            content_hash = hashlib.sha1(norm_text.encode("utf-8")).hexdigest()
            if item["citation"] in seen_citations or content_hash in seen_hashes:
                continue
            seen_citations.add(item["citation"])
            seen_hashes.add(content_hash)
            deduped.append(item)
            if len(deduped) >= top_k:
                break

        return deduped
