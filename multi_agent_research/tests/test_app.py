"""Pytest suite covering ML features, retrieval, agent loop, SQLite logs, and FastAPI."""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import CriticAgent, PlannerAgent, ResearchOrchestrator
from db import get_run, init_db, list_runs, save_run
from main import create_app
from ml import (
    FEATURE_NAMES,
    extract_features,
    features_to_vector,
    load_ranker,
    predict_relevance_scores,
)
from retriever import MarkdownRetriever, make_citation

DOCS_DIR = ROOT / "data" / "docs"
MODEL_PATH = ROOT / "models" / "ranker.joblib"
CITATION_RE = re.compile(r"\[[^\]]+\.md § [^\]]+\]")


# ---------------------------------------------------------------------------
# 1. ML feature extraction & model tests
# ---------------------------------------------------------------------------

def test_ml_features_are_normalized_and_ordered():
    query = "hybrid retrieval tfidf cosine reranking"
    relevant_chunk = (
        "Hybrid retrieval combines TF-IDF cosine similarity with a Scikit-Learn reranker "
        "using query coverage and information density to improve top-K precision."
    )
    irrelevant_chunk = "banana apple orange grape mango kiwi lemon lime pear peach plum"

    rel_feats = extract_features(query, relevant_chunk, position_index=0, total_chunks=4)
    irr_feats = extract_features(query, irrelevant_chunk, position_index=3, total_chunks=4)

    assert tuple(rel_feats.keys()) == FEATURE_NAMES
    for val in list(rel_feats.values()) + list(irr_feats.values()):
        assert 0.0 <= val <= 1.0

    assert rel_feats["query_coverage"] > irr_feats["query_coverage"]
    assert rel_feats["tfidf_cosine"] > irr_feats["tfidf_cosine"]
    assert rel_feats["norm_position"] == pytest.approx(1.0)
    assert irr_feats["norm_position"] == pytest.approx(0.0)


def test_ml_features_handle_empty_inputs():
    feats = extract_features("", "", position_index=0, total_chunks=1)
    assert feats["query_coverage"] == 0.0
    assert feats["tfidf_cosine"] == 0.0
    assert feats["info_density"] == 0.0
    assert feats["norm_position"] == 1.0


def test_trained_model_ranks_relevant_pair_higher():
    assert MODEL_PATH.exists(), "Run python train_model.py before running pytest."
    model = load_ranker(MODEL_PATH)

    good = extract_features(
        "sqlite execution traces parameterized queries",
        "SQLite persists runs, agent_traces, and retrieved_chunks using parameterized queries "
        "to protect against SQL injection while storing execution latency.",
        position_index=1,
        total_chunks=5,
    )
    bad = extract_features(
        "sqlite execution traces parameterized queries",
        "the the and and click here subscribe now read more lorem ipsum dolor sit amet",
        position_index=4,
        total_chunks=5,
    )
    scores = predict_relevance_scores(model, [features_to_vector(good), features_to_vector(bad)])
    assert 0.0 <= scores[0] <= 1.0
    assert 0.0 <= scores[1] <= 1.0
    assert scores[0] > scores[1] + 0.3


# ---------------------------------------------------------------------------
# 2. Markdown chunker & cited retrieval tests
# ---------------------------------------------------------------------------

def test_retriever_chunks_deduplicates_and_cites():
    model = load_ranker(MODEL_PATH)
    retriever = MarkdownRetriever(docs_dir=DOCS_DIR, model=model)

    assert len(retriever.doc_summaries) >= 2
    assert len(retriever.chunks) >= 6

    results = retriever.retrieve("Markdown chunking strategies section headers", top_k=3)
    assert 1 <= len(results) <= 3

    citations = [r["citation"] for r in results]
    assert len(citations) == len(set(citations)), "Retrieved chunks must be deduplicated."
    for item in results:
        assert CITATION_RE.fullmatch(item["citation"])
        assert item["citation"] == make_citation(item["filename"], item["section"])
        assert 0.0 <= item["score"] <= 1.0
        assert set(item["features"].keys()) == set(FEATURE_NAMES)

    assert any("Chunking" in item["section"] for item in results[:2])


# ---------------------------------------------------------------------------
# 3. Multi-agent orchestration & bounded retry loop tests
# ---------------------------------------------------------------------------

def test_planner_generates_two_to_four_sub_queries():
    planner = PlannerAgent()
    for q in [
        "RAG chunking",
        "How does RAG work vs multi-agent orchestration and how do citations prevent hallucinations?",
        "sqlite persistence",
    ]:
        sub_queries, trace = planner.run(q)
        assert 2 <= len(sub_queries) <= 4
        assert trace["agent"] == "PlannerAgent"
        assert trace["duration_ms"] >= 0.0
        assert 0.0 <= trace["confidence"] <= 1.0


def test_orchestrator_returns_cited_answer_and_trace():
    model = load_ranker(MODEL_PATH)
    retriever = MarkdownRetriever(docs_dir=DOCS_DIR, model=model)
    orchestrator = ResearchOrchestrator(retriever=retriever, max_retries=1)

    result = orchestrator.run(
        "How does the Planner-Retriever-Critic pattern use citations and hybrid retrieval?",
        top_k=4,
    )
    assert 2 <= len(result["sub_queries"]) <= 4
    assert len(result["sources"]) >= 1
    assert CITATION_RE.search(result["answer"]), "Final answer must include exact inline citations."
    assert result["retries_used"] <= 1

    agent_names = [step["agent"] for step in result["trace"]]
    assert "PlannerAgent" in agent_names
    assert "RetrieverAgent" in agent_names
    assert "CriticAgent" in agent_names


def test_critic_retry_loop_is_strictly_bounded_to_one():
    model = load_ranker(MODEL_PATH)
    retriever = MarkdownRetriever(docs_dir=DOCS_DIR, model=model)
    orchestrator = ResearchOrchestrator(retriever=retriever, max_retries=1)

    # Deliberately out-of-domain question to force coverage gap detection
    result = orchestrator.run("quantum teleportation warp drive plasma shielding", top_k=3)
    assert result["retries_used"] == 1
    critic_eval_steps = [
        s for s in result["trace"] if s["agent"] == "CriticAgent" and s["status"] != "synthesized"
    ]
    assert len(critic_eval_steps) == 2  # initial check + 1 post-retry check
    assert critic_eval_steps[0]["status"] == "retry_requested"


# ---------------------------------------------------------------------------
# 4. SQLite persistence tests (including SQL injection safety)
# ---------------------------------------------------------------------------

def test_sqlite_persistence_roundtrip_and_parameterization(tmp_path: Path):
    db_file = tmp_path / "test_research.db"
    init_db(db_file)

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
    assert {"runs", "agent_traces", "retrieved_chunks"}.issubset(tables)

    malicious_query = "hybrid retrieval'; DROP TABLE runs; --"
    sample_result = {
        "query": malicious_query,
        "answer": "Grounded answer [rag_basics.md § Hybrid Retrieval and Reranking]",
        "sub_queries": ["hybrid retrieval", "reranking"],
        "overall_confidence": 0.84,
        "coverage_score": 1.0,
        "retries_used": 0,
        "total_duration_ms": 12.5,
        "trace": [
            {
                "agent": "PlannerAgent",
                "attempt": 1,
                "status": "completed",
                "duration_ms": 1.2,
                "confidence": 0.85,
                "summary": "Planned 2 sub-queries.",
                "details": {"sub_queries": ["hybrid retrieval", "reranking"]},
            }
        ],
        "sources": [
            {
                "chunk_id": "rag_basics.md#hybrid-retrieval-and-reranking",
                "citation": "[rag_basics.md § Hybrid Retrieval and Reranking]",
                "filename": "rag_basics.md",
                "section": "Hybrid Retrieval and Reranking",
                "score": 0.88,
                "ml_score": 0.90,
                "features": {
                    "query_coverage": 0.9,
                    "tfidf_cosine": 0.72,
                    "info_density": 0.65,
                    "norm_position": 0.5,
                },
                "excerpt": "Hybrid retrieval merges lexical similarity with ML reranking.",
                "content": "Hybrid retrieval merges lexical similarity with ML reranking.",
                "matched_sub_queries": ["hybrid retrieval"],
            }
        ],
    }

    run_id = save_run(sample_result, db_path=db_file)
    runs = list_runs(db_path=db_file)
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["query"] == malicious_query
    assert runs[0]["source_count"] == 1
    assert runs[0]["trace_count"] == 1

    fetched = get_run(run_id, db_path=db_file)
    assert fetched is not None
    assert fetched["query"] == malicious_query
    assert len(fetched["trace"]) == 1
    assert len(fetched["sources"]) == 1
    assert get_run("nonexistent-id", db_path=db_file) is None


# ---------------------------------------------------------------------------
# 5. FastAPI Gateway endpoint tests
# ---------------------------------------------------------------------------

def test_fastapi_gateway_endpoints(tmp_path: Path):
    test_db = tmp_path / "api_test.db"
    test_app = create_app(docs_dir=DOCS_DIR, model_path=MODEL_PATH, db_path=test_db)

    with TestClient(test_app) as client:
        # Static UI & favicon
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "Multi Agent Assistant" in r_index.text
        r_icon = client.get("/favicon.ico")
        assert r_icon.status_code == 200
        assert "<svg" in r_icon.text

        # Health check
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["doc_count"] >= 2
        assert health["chunk_count"] >= 6

        # Validation rejects blank queries
        r_bad = client.post("/api/research", json={"query": "   "})
        assert r_bad.status_code == 422

        # Valid research call
        r_res = client.post(
            "/api/research",
            json={"query": "How does SQLite persist agent traces and prevent SQL injection?"},
        )
        assert r_res.status_code == 200
        payload = r_res.json()
        assert payload["run_id"]
        assert CITATION_RE.search(payload["answer"])
        assert len(payload["sources"]) >= 1
        assert len(payload["trace"]) >= 4

        # List runs & fetch run detail
        r_runs = client.get("/api/runs")
        assert r_runs.status_code == 200
        runs_data = r_runs.json()
        assert runs_data["count"] == 1
        assert runs_data["runs"][0]["id"] == payload["run_id"]

        r_detail = client.get(f"/api/runs/{payload['run_id']}")
        assert r_detail.status_code == 200
        assert r_detail.json()["query"] == payload["query"]

        # 404 on unknown run
        assert client.get("/api/runs/does-not-exist").status_code == 404


def test_knowledge_base_upload_model_info_and_stats(tmp_path: Path):
    import shutil

    docs_copy = tmp_path / "docs"
    shutil.copytree(DOCS_DIR, docs_copy)
    test_db = tmp_path / "features_test.db"
    test_app = create_app(docs_dir=docs_copy, model_path=MODEL_PATH, db_path=test_db)

    with TestClient(test_app) as client:
        # Model info exposes 4 normalized feature weights
        r_model = client.get("/api/model/info")
        assert r_model.status_code == 200
        model_data = r_model.json()
        assert model_data["model_loaded"] is True
        assert set(model_data["weights"].keys()) == set(FEATURE_NAMES)

        # Path traversal is rejected
        r_bad_doc = client.post(
            "/api/docs",
            json={"filename": "../escape.md", "content": "## Test\nValid content length for rejection."},
        )
        assert r_bad_doc.status_code == 422

        # Upload a new Markdown document and query it immediately
        r_add = client.post(
            "/api/docs",
            json={
                "filename": "vector_index_notes.md",
                "content": (
                    "# Vector Indexing Notes\n\n"
                    "## HNSW Graph Search\n"
                    "Hierarchical Navigable Small World (HNSW) graphs accelerate approximate nearest "
                    "neighbor vector retrieval with logarithmic search complexity and high recall."
                ),
            },
        )
        assert r_add.status_code == 200
        assert r_add.json()["filename"] == "vector_index_notes.md"

        r_get_doc = client.get("/api/docs/vector_index_notes.md")
        assert r_get_doc.status_code == 200
        assert r_get_doc.json()["chunk_count"] == 1

        r_research = client.post(
            "/api/research",
            json={"query": "How does HNSW graph search accelerate vector retrieval?"},
        )
        assert r_research.status_code == 200
        citations = [s["citation"] for s in r_research.json()["sources"]]
        assert "[vector_index_notes.md § HNSW Graph Search]" in citations

        # Stats endpoint reflects the saved run
        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["total_runs"] == 1
        assert r_stats.json()["total_citations"] >= 1

        # Clean deletion reloads retriever
        r_del = client.delete("/api/docs/vector_index_notes.md")
        assert r_del.status_code == 200
        assert client.get("/api/docs/vector_index_notes.md").status_code == 404


def test_courtroom_mode_pro_con_lawyers_and_judge(tmp_path: Path):
    test_db = tmp_path / "court_test.db"
    test_app = create_app(docs_dir=DOCS_DIR, model_path=MODEL_PATH, db_path=test_db)

    with TestClient(test_app) as client:
        r_court = client.post(
            "/api/research",
            json={
                "query": "Should we adopt heading-based Markdown chunking with a LogisticRegression reranker?",
                "mode": "court",
                "top_k": 5,
            },
        )
        assert r_court.status_code == 200
        data = r_court.json()
        assert data["mode"] == "court"
        assert data["verdict"]
        assert "Plus — ProLawyerAgent" in data["answer"]
        assert "Minus — ConLawyerAgent" in data["answer"]
        assert "Presiding Judge's Verdict" in data["answer"]
        assert CITATION_RE.search(data["answer"])

        agents = [step["agent"] for step in data["trace"]]
        assert "ProLawyerAgent" in agents
        assert "ConLawyerAgent" in agents
        assert "JudgeAgent" in agents

        # Persisted in SQLite and reloadable via GET /api/runs/{run_id}
        r_saved = client.get(f"/api/runs/{data['run_id']}")
        assert r_saved.status_code == 200
        saved_agents = [s["agent"] for s in r_saved.json()["trace"]]
        assert "ProLawyerAgent" in saved_agents
        assert "ConLawyerAgent" in saved_agents
        assert "JudgeAgent" in saved_agents


def test_netlify_handler_health_and_research():
    from netlify.functions.api import handler

    event = {
        "version": "2.0",
        "routeKey": "GET /api/health",
        "rawPath": "/api/health",
        "rawQueryString": "",
        "headers": {"host": "multi-agent-assistant.netlify.app"},
        "requestContext": {
            "http": {
                "method": "GET",
                "path": "/api/health",
                "sourceIp": "127.0.0.1",
            }
        },
        "isBase64Encoded": False,
    }
    response = handler(event, {})
    assert response["statusCode"] == 200
    assert '"model_loaded":true' in response["body"].replace(" ", "")
