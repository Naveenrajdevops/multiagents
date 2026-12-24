"""Train the custom Scikit-Learn relevance ranker on synthetic query-chunk pairs."""

from __future__ import annotations

import inspect
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml import FEATURE_NAMES, extract_features, features_to_vector

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ranker.joblib"


def build_synthetic_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate diverse positive, partial, and negative synthetic (query, chunk) pairs."""
    rng = random.Random(seed)

    # Topic -> (queries, strong_chunks)
    topics: dict[str, tuple[list[str], list[str]]] = {
        "rag_architecture": (
            [
                "how does RAG architecture work",
                "retrieval augmented generation pipeline phases",
                "offline ingestion and online querying in RAG",
                "why separate retrieval from generation",
            ],
            [
                "Retrieval-Augmented Generation combines non-parametric document retrieval with synthesis. "
                "The pipeline uses offline ingestion to index chunks and online querying to fetch grounded "
                "passages with provenance metadata at request time.",
                "A RAG architecture fetches factual text passages from an external Markdown knowledge base "
                "instead of relying solely on memorized parameters, making updates effortless without retraining.",
            ],
        ),
        "chunking": (
            [
                "how should markdown documents be chunked",
                "best chunking strategy for section headers",
                "preserve semantic coherence during splitting",
                "sliding window overlap and section metadata",
            ],
            [
                "Splitting Markdown documents on section headers preserves semantic coherence while keeping "
                "chunks compact for relevance scoring. Each chunk stores filename, section title, and exact "
                "citation metadata such as filename and section.",
                "Effective chunking avoids cutting sentences in half. For very long sections, recursive "
                "paragraph splitting with 10 to 15 percent overlap prevents boundary facts from being lost.",
            ],
        ),
        "hybrid_retrieval": (
            [
                "what is hybrid retrieval and reranking",
                "combine tfidf cosine with machine learning ranker",
                "deduplicate top k retrieved chunks",
                "scikit learn chunk relevance scorer features",
            ],
            [
                "Hybrid retrieval merges lexical TF-IDF cosine similarity with a Scikit-Learn reranker using "
                "query coverage, information density, and normalized position. Deduplicating by document section "
                "improves top-K precision and diversity.",
                "Pure keyword search captures exact terminology and acronyms, while learned reranking scores "
                "each query-chunk pair across normalized features to suppress false positives and improve precision.",
            ],
        ),
        "citations": (
            [
                "how to prevent hallucinations with citations",
                "grounding answers with inline source citations",
                "what to do when evidence is missing",
                "traceable claims and audit trail",
            ],
            [
                "Faithful grounding requires every factual claim to reference an exact inline citation so "
                "reviewers can verify claims rapidly and spot unsupported statements or hallucinations immediately.",
                "When retrieved evidence does not cover a question, the assistant explicitly states what is "
                "missing rather than fabricating details, recording confidence scores as an audit trail.",
            ],
        ),
        "multi_agent": (
            [
                "explain planner retriever critic multi agent pattern",
                "how do specialized agents collaborate",
                "role of planner agent and critic agent",
                "modular agent orchestration trace events",
            ],
            [
                "The Planner-Retriever-Critic pattern splits research into specialized roles: PlannerAgent "
                "generates focused sub-queries, RetrieverAgent gathers cited evidence, and CriticAgent evaluates "
                "coverage before synthesizing the final answer with full trace events.",
                "Separating planning, retrieval, and critique provides clear debugging boundaries, structured "
                "execution traces, wall-clock latency measurements, and confidence scores for each step.",
            ],
        ),
        "query_decomposition": (
            [
                "how does query decomposition split compound questions",
                "breaking user prompts into sub queries",
                "conjunctions and comparison markers in planning",
                "expand short ambiguous questions",
            ],
            [
                "Query decomposition splits compound questions on conjunctions, contrast markers like versus, "
                "and clause boundaries into 2 to 4 focused sub-queries while preserving domain keywords.",
                "For short or ambiguous questions, the planner expands coverage across definitions, mechanics, "
                "and trade-offs while bounding sub-query count to avoid retrieval noise.",
            ],
        ),
        "retry_loop": (
            [
                "how does self correction retry loop work",
                "bounded retry budget max retries critic",
                "refining query when coverage gaps exist",
                "prevent infinite loops during retrieval",
            ],
            [
                "CriticAgent checks whether retrieved chunks satisfy each planned sub-query. When coverage gaps "
                "exist, it performs a bounded self-correction retry with max_retries equal to 1 using a refined query.",
                "Bounding self-correction to a single refinement pass guarantees predictable latency and prevents "
                "runaway looping while merging newly retrieved evidence and removing duplicates.",
            ],
        ),
        "sqlite_persistence": (
            [
                "sqlite schema for execution traces and runs",
                "persist agent traces and retrieved chunks",
                "parameterized queries prevent sql injection",
                "store historical research runs in database",
            ],
            [
                "Persisting runs, agent_traces, and retrieved_chunks in SQLite supports historical inspection, "
                "confidence tracking, and regression analysis. All queries use parameterized placeholders to "
                "defend against SQL injection.",
                "Each persisted trace row records agent name, attempt number, status, execution duration in "
                "milliseconds, confidence score, and structured details linked to the parent run identifier.",
            ],
        ),
        "fastapi_gateway": (
            [
                "single fastapi gateway architecture",
                "load joblib model once at startup lifespan",
                "serve static frontend without cors issues",
                "pydantic validation and health endpoint",
            ],
            [
                "Serving the static HTML dashboard and REST API endpoints from one FastAPI gateway avoids CORS "
                "configuration overhead. Lifespan startup loads ranker.joblib once for fast in-memory scoring.",
                "The gateway validates research prompts with Pydantic schemas, reports model status on the health "
                "endpoint, and exposes past run details for interactive sidebar reloading.",
            ],
        ),
        "testing_guardrails": (
            [
                "pytest suite verifying ml features and api",
                "input validation and html escaping safety",
                "offline regression testing for research assistant",
                "interpretable logistic regression weights",
            ],
            [
                "Automated pytest suites verify normalized feature bounds, deterministic chunk citations, "
                "bounded retry termination, parameterized SQLite inserts, and FastAPI endpoint validation.",
                "Safe local tools combine strict Pydantic input validation, parameterized SQL queries, and HTML "
                "escaping before Markdown rendering to prevent injection and XSS issues.",
            ],
        ),
    }

    filler_chunks = [
        "the the the and and in to of for is a an this that it on with by as at from or be are",
        "click here click here subscribe now read more read more menu home contact footer terms privacy",
        "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt labore",
        "misc notes todo update later placeholder text placeholder text draft section empty header",
        "copyright reserved navigation sidebar banner advertisement cookie policy settings preferences",
    ]

    corpus_texts = [chunk for _, chunks in topics.values() for chunk in chunks] + filler_chunks
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
        sublinear_tf=True,
    )
    vectorizer.fit(corpus_texts)

    X_rows: list[list[float]] = []
    y_rows: list[int] = []

    def add_pair(query: str, chunk: str, pos_idx: int, total: int, label: int) -> None:
        q_vec = vectorizer.transform([query])
        c_vec = vectorizer.transform([chunk])
        cos_sim = float(cosine_similarity(q_vec, c_vec)[0, 0])
        feats = extract_features(
            query=query,
            chunk_text=chunk,
            position_index=pos_idx,
            total_chunks=total,
            tfidf_cosine=cos_sim,
        )
        X_rows.append(features_to_vector(feats))
        y_rows.append(label)

    topic_names = list(topics.keys())
    for topic in topic_names:
        queries, chunks = topics[topic]
        # Positives: matched topic query & chunk across varying positions
        for q in queries:
            for c in chunks:
                add_pair(q, c, rng.randint(0, 4), 5, 1)

        # Hard negatives: query paired with unrelated topic chunk
        other_topics = [t for t in topic_names if t != topic]
        for q in queries:
            for neg_topic in rng.sample(other_topics, k=2):
                neg_chunk = rng.choice(topics[neg_topic][1])
                add_pair(q, neg_chunk, rng.randint(0, 4), 5, 0)

        # Boilerplate / low-density negatives
        for q in rng.sample(queries, k=2):
            add_pair(q, rng.choice(filler_chunks), rng.randint(0, 4), 5, 0)

    # Extra synthetic boundary pairs to calibrate probabilities smoothly
    for _ in range(80):
        cov = rng.uniform(0.55, 1.0)
        cos = rng.uniform(0.32, 0.95)
        dens = rng.uniform(0.45, 0.90)
        pos = rng.uniform(0.0, 1.0)
        X_rows.append([cov, cos, dens, pos])
        y_rows.append(1)

    for _ in range(80):
        cov = rng.uniform(0.0, 0.35)
        cos = rng.uniform(0.0, 0.25)
        dens = rng.uniform(0.05, 0.70)
        pos = rng.uniform(0.0, 1.0)
        X_rows.append([cov, cos, dens, pos])
        y_rows.append(0)

    # High-overlap but very low density / spam negative examples
    for _ in range(24):
        cov = rng.uniform(0.4, 0.8)
        cos = rng.uniform(0.15, 0.35)
        dens = rng.uniform(0.02, 0.20)
        pos = rng.uniform(0.0, 1.0)
        X_rows.append([cov, cos, dens, pos])
        y_rows.append(0)

    # Realistic high-density irrelevant chunks so coverage & cosine lead ranking
    for _ in range(60):
        cov = rng.uniform(0.0, 0.28)
        cos = rng.uniform(0.0, 0.18)
        dens = rng.uniform(0.55, 0.90)
        pos = rng.uniform(0.0, 1.0)
        X_rows.append([cov, cos, dens, pos])
        y_rows.append(0)

    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=int)


def _make_logistic_regression() -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=0.4, max_iter=1000, random_state=42)
    return LogisticRegression(C=2.5, max_iter=1000, random_state=42)


def train_and_save(model_path: Path = MODEL_PATH) -> Pipeline:
    """Train LogisticRegression pipeline and save it to models/ranker.joblib."""
    X, y = build_synthetic_dataset(seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", _make_logistic_regression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    clf = pipeline.named_steps["classifier"]
    print(f"Dataset size: {len(X)} pairs (pos={int(y.sum())}, neg={int((y == 0).sum())})")
    print(f"Holdout accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    print("Learned feature weights (standardized):")
    for name, coef in zip(FEATURE_NAMES, clf.coef_[0]):
        print(f"  - {name:15s}: {coef:+.4f}")
    print(f"Saved model to: {model_path}")
    return pipeline


if __name__ == "__main__":
    train_and_save()
