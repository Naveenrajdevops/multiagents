"""Multi-agent orchestration: PlannerAgent -> RetrieverAgent -> CriticAgent."""

from __future__ import annotations

import re
import time
from typing import Any

from ml import compute_query_coverage, tokenize
from retriever import MarkdownRetriever

_SPLIT_RE = re.compile(
    r"\s*(?:\?|;|\bvs\.?\b|\bversus\b|\bcompared\s+to\b|\band\s+how\b|\band\s+why\b|\bas\s+well\s+as\b|\band\b)\s*",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_SYNONYM_HINTS: dict[str, list[str]] = {
    "rag": ["retrieval", "augmented", "generation", "grounding"],
    "chunk": ["chunking", "markdown", "section", "headers"],
    "citation": ["citations", "grounding", "inline", "hallucinations"],
    "hallucination": ["citations", "grounding", "missing", "evidence"],
    "rank": ["reranking", "tfidf", "cosine", "scikit", "features"],
    "score": ["relevance", "query_coverage", "info_density", "norm_position"],
    "ml": ["scikit", "logistic", "features", "ranker"],
    "agent": ["planner", "retriever", "critic", "orchestration"],
    "retry": ["self-correction", "bounded", "max_retries", "loop"],
    "loop": ["retry", "bounded", "self-correction", "max_retries"],
    "db": ["sqlite", "persistence", "traces", "parameterized"],
    "database": ["sqlite", "runs", "agent_traces", "retrieved_chunks"],
    "log": ["traceability", "sqlite", "execution", "duration"],
    "api": ["fastapi", "gateway", "lifespan", "pydantic"],
    "security": ["guardrails", "parameterized", "escaping", "validation"],
    "test": ["pytest", "verification", "regression", "bounds"],
}


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _clean_sub_query(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip(" ,.;:!?-")
    return cleaned


class PlannerAgent:
    """Decomposes a user's question into 2–4 focused sub-queries."""

    name = "PlannerAgent"

    def run(self, query: str) -> tuple[list[str], dict[str, Any]]:
        t0 = _now_ms()
        normalized = _clean_sub_query(query)
        candidates: list[str] = []

        # Split compound questions on logical connectors
        parts = [_clean_sub_query(p) for p in _SPLIT_RE.split(normalized)]
        meaningful_parts = [p for p in parts if len(tokenize(p, remove_stopwords=True)) >= 2]

        if len(meaningful_parts) >= 2:
            candidates.extend(meaningful_parts)
        else:
            candidates.append(normalized)

        # Always keep the full normalized question as anchor if not redundant
        if normalized and all(normalized.lower() != c.lower() for c in candidates):
            candidates.insert(0, normalized)

        # Extract core topic terms for expansion if we have fewer than 2 sub-queries
        core_terms = tokenize(normalized, remove_stopwords=True)
        unique_core: list[str] = []
        for term in core_terms:
            if term not in unique_core:
                unique_core.append(term)
        topic_phrase = " ".join(unique_core[:5]) or normalized

        expansion_templates = [
            f"{topic_phrase} architecture workflow and core concepts",
            f"{topic_phrase} implementation features and mechanisms",
            f"{topic_phrase} citations evaluation and failure mitigations",
        ]
        for expanded in expansion_templates:
            if len(candidates) >= 2 and len(meaningful_parts) >= 2:
                break
            if len(candidates) >= 3:
                break
            candidates.append(_clean_sub_query(expanded))

        # Deduplicate preserving order and enforce 2 <= len <= 4
        sub_queries: list[str] = []
        seen: set[str] = set()
        for cand in candidates:
            key = cand.lower()
            if not cand or key in seen:
                continue
            seen.add(key)
            sub_queries.append(cand)
            if len(sub_queries) >= 4:
                break

        if len(sub_queries) < 2:
            fallback = f"{topic_phrase} overview and best practices"
            if fallback.lower() not in seen:
                sub_queries.append(fallback)
            else:
                sub_queries.append(f"{normalized} details")

        duration_ms = round(_now_ms() - t0, 2)
        confidence = round(min(0.96, 0.72 + 0.06 * len(sub_queries)), 4)

        trace = {
            "agent": self.name,
            "attempt": 1,
            "status": "completed",
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": f"Decomposed query into {len(sub_queries)} focused sub-queries.",
            "details": {
                "original_query": normalized,
                "sub_queries": sub_queries,
                "core_terms": unique_core[:8],
            },
        }
        return sub_queries, trace


class RetrieverAgent:
    """Queries MarkdownRetriever for each sub-query and merges cited evidence."""

    name = "RetrieverAgent"

    def __init__(self, retriever: MarkdownRetriever) -> None:
        self.retriever = retriever

    def run(
        self,
        sub_queries: list[str],
        top_k_per_query: int = 3,
        max_total_chunks: int = 6,
        attempt: int = 1,
        existing_chunks: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = _now_ms()
        merged: dict[str, dict[str, Any]] = {}
        per_query_stats: list[dict[str, Any]] = []

        # Seed with prior evidence if running a retry pass
        for prev in existing_chunks or []:
            copy_item = dict(prev)
            copy_item["matched_sub_queries"] = list(prev.get("matched_sub_queries", []))
            merged[copy_item["citation"]] = copy_item

        new_citations: list[str] = []
        for sq in sub_queries:
            hits = self.retriever.retrieve(sq, top_k=top_k_per_query)
            per_query_stats.append(
                {
                    "sub_query": sq,
                    "hits": len(hits),
                    "top_score": hits[0]["score"] if hits else 0.0,
                    "top_citation": hits[0]["citation"] if hits else None,
                }
            )
            for hit in hits:
                cit = hit["citation"]
                if cit not in merged:
                    item = dict(hit)
                    item["matched_sub_queries"] = [sq]
                    merged[cit] = item
                    new_citations.append(cit)
                else:
                    existing = merged[cit]
                    if sq not in existing["matched_sub_queries"]:
                        existing["matched_sub_queries"].append(sq)
                    if hit["score"] > existing["score"]:
                        matched_sqs = existing["matched_sub_queries"]
                        updated = dict(hit)
                        updated["matched_sub_queries"] = matched_sqs
                        merged[cit] = updated

        ranked = sorted(
            merged.values(),
            key=lambda x: (x["score"], x["ml_score"], len(x.get("matched_sub_queries", []))),
            reverse=True,
        )[:max_total_chunks]

        top_scores = [c["score"] for c in ranked[:3]]
        confidence = round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0
        duration_ms = round(_now_ms() - t0, 2)

        trace = {
            "agent": self.name,
            "attempt": attempt,
            "status": "completed",
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": (
                f"Retrieved {len(ranked)} deduplicated cited chunk(s) "
                f"({len(new_citations)} new) across {len(sub_queries)} sub-query(ies)."
            ),
            "details": {
                "per_query_stats": per_query_stats,
                "citations": [c["citation"] for c in ranked],
                "new_citations": new_citations,
                "model_loaded": self.retriever.model_loaded,
            },
        }
        return ranked, trace


class CriticAgent:
    """Evaluates evidence coverage, triggers at most 1 retry, and synthesizes answer."""

    name = "CriticAgent"

    def __init__(
        self,
        coverage_threshold: float = 0.75,
        min_subquery_coverage: float = 0.45,
        min_chunk_score: float = 0.40,
        max_retries: int = 1,
    ) -> None:
        self.coverage_threshold = coverage_threshold
        self.min_subquery_coverage = min_subquery_coverage
        self.min_chunk_score = min_chunk_score
        self.max_retries = max_retries

    def evaluate(
        self,
        query: str,
        sub_queries: list[str],
        chunks: list[dict[str, Any]],
        attempt: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = _now_ms()
        covered: list[str] = []
        uncovered: list[str] = []
        sub_query_evals: list[dict[str, Any]] = []
        missing_terms: list[str] = []

        for sq in sub_queries:
            best_cov = 0.0
            best_score = 0.0
            best_cit = None
            for chunk in chunks:
                combined = f"{chunk.get('doc_title', '')} {chunk.get('section', '')} {chunk['content']}"
                cov = compute_query_coverage(sq, combined)
                if cov > best_cov or (cov == best_cov and chunk["score"] > best_score):
                    best_cov = cov
                    best_score = chunk["score"]
                    best_cit = chunk["citation"]

            is_covered = best_cov >= self.min_subquery_coverage and best_score >= self.min_chunk_score
            sub_query_evals.append(
                {
                    "sub_query": sq,
                    "covered": is_covered,
                    "term_coverage": round(best_cov, 4),
                    "best_score": round(best_score, 4),
                    "best_citation": best_cit,
                }
            )
            if is_covered:
                covered.append(sq)
            else:
                uncovered.append(sq)
                all_chunk_text = " ".join(c["content"].lower() for c in chunks)
                for tok in tokenize(sq, remove_stopwords=True):
                    if tok not in all_chunk_text and tok not in missing_terms:
                        missing_terms.append(tok)

        coverage_score = round(len(covered) / len(sub_queries), 4) if sub_queries else 0.0
        top_avg = (
            round(sum(c["score"] for c in chunks[:3]) / len(chunks[:3]), 4) if chunks else 0.0
        )
        confidence = round(0.55 * coverage_score + 0.45 * top_avg, 4)

        has_gaps = (
            coverage_score < self.coverage_threshold
            or top_avg < 0.55
            or len(chunks) < 2
        )
        should_retry = has_gaps and attempt <= self.max_retries
        refined_query = (
            self._build_refined_query(query, uncovered, missing_terms) if should_retry else None
        )

        status = "retry_requested" if should_retry else ("completed" if not has_gaps else "completed_with_gaps")
        if should_retry:
            summary = (
                f"Coverage {coverage_score:.0%} ({len(covered)}/{len(sub_queries)} sub-queries) "
                f"with gaps detected; requesting 1 self-correction pass."
            )
        elif has_gaps:
            summary = (
                f"Final evaluation after bounded retries: coverage {coverage_score:.0%} "
                f"({len(covered)}/{len(sub_queries)} sub-queries). Synthesizing with gap disclosure."
            )
        else:
            summary = (
                f"All quality checks passed: coverage {coverage_score:.0%} "
                f"({len(covered)}/{len(sub_queries)} sub-queries), avg top score {top_avg:.2f}."
            )

        duration_ms = round(_now_ms() - t0, 2)
        evaluation = {
            "coverage_score": coverage_score,
            "avg_top_score": top_avg,
            "confidence": confidence,
            "covered": covered,
            "uncovered": uncovered,
            "missing_terms": missing_terms[:8],
            "has_gaps": has_gaps,
            "should_retry": should_retry,
            "refined_query": refined_query,
            "sub_query_evals": sub_query_evals,
        }
        trace = {
            "agent": self.name,
            "attempt": attempt,
            "status": status,
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": summary,
            "details": {
                "coverage_score": coverage_score,
                "avg_top_score": top_avg,
                "has_gaps": has_gaps,
                "should_retry": should_retry,
                "refined_query": refined_query,
                "missing_terms": missing_terms[:8],
                "sub_query_evals": sub_query_evals,
            },
        }
        return evaluation, trace

    def _build_refined_query(
        self,
        original_query: str,
        uncovered: list[str],
        missing_terms: list[str],
    ) -> str:
        expansion_tokens: list[str] = []
        base_tokens = tokenize(" ".join(uncovered or [original_query]), remove_stopwords=True)
        for tok in list(missing_terms) + base_tokens:
            if tok not in expansion_tokens:
                expansion_tokens.append(tok)
            for key, hints in _SYNONYM_HINTS.items():
                if key in tok or tok in key:
                    for hint in hints:
                        if hint not in expansion_tokens:
                            expansion_tokens.append(hint)
        focus = " ".join(expansion_tokens[:10])
        return f"{focus}".strip() or original_query

    def synthesize_answer(
        self,
        query: str,
        sub_queries: list[str],
        chunks: list[dict[str, Any]],
        evaluation: dict[str, Any],
        retries_used: int,
    ) -> str:
        """Produce a grounded Markdown answer with exact [filename.md § Section] citations."""
        if not chunks:
            return (
                "## Executive Summary\n"
                f"I could not find relevant passages in the local knowledge base for **\"{query}\"**.\n\n"
                "## Evidence Gaps\n"
                "- No Markdown sections matched above zero relevance. Consider adding relevant `.md` "
                "documentation under `data/docs/` or broadening your question.\n"
            )

        # Pick top informative sentence per top chunk
        lead_bullets: list[str] = []
        for chunk in chunks[:3]:
            best_sentence = self._pick_best_sentence(query, chunk["content"])
            lead_bullets.append(f"{best_sentence} {chunk['citation']}")

        summary_paragraph = " ".join(lead_bullets[:2])

        # Build Key Findings grouped by sub-query or top chunks
        findings_lines: list[str] = []
        used_citations: set[str] = set()
        for idx, chunk in enumerate(chunks[:5], start=1):
            sentences = self._split_sentences(chunk["content"])
            # Score sentences by overlap with original query + matched sub-queries
            rank_query = " ".join([query] + chunk.get("matched_sub_queries", []))
            scored_sents = sorted(
                sentences,
                key=lambda s: compute_query_coverage(rank_query, s),
                reverse=True,
            )
            chosen = " ".join(scored_sents[:2]) if scored_sents else chunk["excerpt"]
            findings_lines.append(
                f"{idx}. **{chunk['section']}** — {chosen} {chunk['citation']}"
            )
            used_citations.add(chunk["citation"])

        # Verification & Gap section
        coverage_pct = round(evaluation["coverage_score"] * 100)
        uncovered = evaluation.get("uncovered", [])
        notes: list[str] = [
            f"- **Coverage:** {coverage_pct}% of planned sub-queries "
            f"({len(evaluation['covered'])}/{len(sub_queries)}) supported by high-confidence sections.",
            f"- **Self-Correction Pass:** {'Performed 1 bounded retry with a refined query.' if retries_used else 'Not needed — initial retrieval met the coverage threshold.'}",
        ]
        if uncovered:
            missing_str = ", ".join(f"`{t}`" for t in evaluation.get("missing_terms", [])[:6])
            gap_msg = f"- **Knowledge Base Gaps:** Limited evidence for: {'; '.join(uncovered)}."
            if missing_str:
                gap_msg += f" Unmatched terms: {missing_str}."
            notes.append(gap_msg)
        else:
            notes.append("- **Knowledge Base Gaps:** None detected across planned sub-queries.")

        source_lines = [
            f"- {c['citation']} — relevance score `{c['score']:.3f}` (ML `{c['ml_score']:.3f}`, "
            f"coverage `{c['features']['query_coverage']:.2f}`, cosine `{c['features']['tfidf_cosine']:.2f}`)"
            for c in chunks
        ]

        return (
            "## Executive Summary\n"
            f"{summary_paragraph}\n\n"
            "## Key Findings\n"
            + "\n".join(findings_lines)
            + "\n\n"
            "## Verification & Coverage\n"
            + "\n".join(notes)
            + "\n\n"
            "## Cited Sources\n"
            + "\n".join(source_lines)
            + "\n"
        )

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        return [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) > 15]

    def _pick_best_sentence(self, query: str, text: str) -> str:
        sentences = self._split_sentences(text)
        if not sentences:
            return text.strip()[:220]
        return max(sentences, key=lambda s: compute_query_coverage(query, s))


class ResearchOrchestrator:
    """Runs PlannerAgent -> RetrieverAgent -> CriticAgent with max_retries=1."""

    def __init__(self, retriever: MarkdownRetriever, max_retries: int = 1) -> None:
        self.planner = PlannerAgent()
        self.retriever_agent = RetrieverAgent(retriever)
        self.critic = CriticAgent(max_retries=max_retries)
        self.max_retries = max_retries

    def run(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Execute full multi-agent pipeline and return answer, sources, and trace."""
        start_ms = _now_ms()
        trace: list[dict[str, Any]] = []

        # 1. Planning
        sub_queries, planner_trace = self.planner.run(query)
        trace.append(planner_trace)

        # 2. Initial Retrieval
        chunks, retriever_trace = self.retriever_agent.run(
            sub_queries=sub_queries,
            top_k_per_query=max(2, min(4, top_k)),
            max_total_chunks=max(top_k, 5),
            attempt=1,
        )
        trace.append(retriever_trace)

        # 3. Initial Critique
        evaluation, critic_trace = self.critic.evaluate(
            query=query,
            sub_queries=sub_queries,
            chunks=chunks,
            attempt=1,
        )
        trace.append(critic_trace)

        # 4. Bounded Self-Correction Retry Loop (at most max_retries=1)
        retries_used = 0
        while evaluation["should_retry"] and retries_used < self.max_retries:
            retries_used += 1
            refined = evaluation["refined_query"] or query
            chunks, retry_ret_trace = self.retriever_agent.run(
                sub_queries=[refined],
                top_k_per_query=max(3, top_k),
                max_total_chunks=max(top_k, 6),
                attempt=retries_used + 1,
                existing_chunks=chunks,
            )
            trace.append(retry_ret_trace)

            evaluation, retry_crit_trace = self.critic.evaluate(
                query=query,
                sub_queries=sub_queries,
                chunks=chunks,
                attempt=retries_used + 1,
            )
            trace.append(retry_crit_trace)

        # Keep top_k sources ordered by final score
        final_sources = chunks[:top_k]

        # 5. Final Grounded Synthesis
        synth_t0 = _now_ms()
        answer = self.critic.synthesize_answer(
            query=query,
            sub_queries=sub_queries,
            chunks=final_sources,
            evaluation=evaluation,
            retries_used=retries_used,
        )
        synth_ms = round(_now_ms() - synth_t0, 2)
        trace.append(
            {
                "agent": "CriticAgent",
                "attempt": retries_used + 1,
                "status": "synthesized",
                "duration_ms": synth_ms,
                "confidence": evaluation["confidence"],
                "summary": f"Synthesized cited Markdown answer referencing {len(final_sources)} source(s).",
                "details": {
                    "phase": "synthesis",
                    "cited_count": len(final_sources),
                    "answer_chars": len(answer),
                },
            }
        )

        total_duration_ms = round(_now_ms() - start_ms, 2)
        return {
            "query": query.strip(),
            "mode": "research",
            "answer": answer,
            "sub_queries": sub_queries,
            "sources": final_sources,
            "trace": trace,
            "overall_confidence": evaluation["confidence"],
            "coverage_score": evaluation["coverage_score"],
            "retries_used": retries_used,
            "total_duration_ms": total_duration_ms,
        }


# ---------------------------------------------------------------------------
# Courtroom Mode: ProLawyerAgent + ConLawyerAgent -> JudgeAgent
# ---------------------------------------------------------------------------

_PLUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "advantage",
        "advantages",
        "benefit",
        "benefits",
        "reliable",
        "accurate",
        "precision",
        "fast",
        "low-latency",
        "lightweight",
        "transparent",
        "auditable",
        "modular",
        "interpretable",
        "prevent",
        "prevents",
        "protect",
        "robust",
        "guarantee",
        "guarantees",
        "preserve",
        "preserves",
        "effective",
        "improve",
        "improves",
        "safe",
        "verify",
        "consistent",
        "clean",
    }
)

_MINUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "risk",
        "risks",
        "limitation",
        "limitations",
        "drawback",
        "failure",
        "failures",
        "gap",
        "gaps",
        "missing",
        "noise",
        "noisy",
        "mismatch",
        "latency",
        "overhead",
        "cost",
        "blind",
        "unanswerable",
        "ambiguous",
        "hallucination",
        "hallucinations",
        "dominate",
        "naive",
        "penalty",
        "penalize",
        "trade-off",
        "trade-offs",
        "challenge",
        "limitation",
        "cannot",
        "without",
        "avoid",
        "loss",
    }
)


def _sentence_stance_score(sentence: str, query: str, stance_words: frozenset[str]) -> float:
    tokens = set(tokenize(sentence, remove_stopwords=False))
    stance_hits = len(tokens & stance_words)
    relevance = compute_query_coverage(query, sentence)
    return relevance + 0.25 * stance_hits


class ProLawyerAgent:
    """Advocate for the decision (Plus): gathers supporting evidence and strengths."""

    name = "ProLawyerAgent"

    def __init__(self, retriever: MarkdownRetriever) -> None:
        self.retriever = retriever

    def argue(
        self,
        decision_topic: str,
        top_k: int = 4,
        attempt: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        t0 = _now_ms()
        pro_query = f"{decision_topic} benefits advantages strengths reliability effectiveness"
        chunks = self.retriever.retrieve(pro_query, top_k=top_k)

        points: list[str] = []
        for chunk in chunks[:4]:
            sentences = CriticAgent._split_sentences(chunk["content"])
            best = (
                max(sentences, key=lambda s: _sentence_stance_score(s, decision_topic, _PLUS_KEYWORDS))
                if sentences
                else chunk["excerpt"]
            )
            points.append(f"{best} {chunk['citation']}")

        avg_score = sum(c["score"] for c in chunks[:3]) / len(chunks[:3]) if chunks else 0.0
        confidence = round(min(0.98, avg_score), 4)
        duration_ms = round(_now_ms() - t0, 2)

        brief = {
            "side": "PRO (Plus)",
            "query_used": pro_query,
            "points": points,
            "strength_score": confidence,
            "citations": [c["citation"] for c in chunks],
        }
        trace = {
            "agent": self.name,
            "attempt": attempt,
            "status": "completed",
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": f"Presented {len(points)} supporting argument(s) (Plus) citing {len(chunks)} source(s).",
            "details": brief,
        }
        return brief, chunks, trace


class ConLawyerAgent:
    """Opposing Counsel (Minus): argues risks, trade-offs, limitations, and gaps."""

    name = "ConLawyerAgent"

    def __init__(self, retriever: MarkdownRetriever) -> None:
        self.retriever = retriever

    def argue(
        self,
        decision_topic: str,
        top_k: int = 4,
        attempt: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        t0 = _now_ms()
        con_query = f"{decision_topic} risks limitations failure modes trade-offs gaps overhead"
        chunks = self.retriever.retrieve(con_query, top_k=top_k)

        points: list[str] = []
        for chunk in chunks[:4]:
            sentences = CriticAgent._split_sentences(chunk["content"])
            best = (
                max(sentences, key=lambda s: _sentence_stance_score(s, decision_topic, _MINUS_KEYWORDS))
                if sentences
                else chunk["excerpt"]
            )
            points.append(f"{best} {chunk['citation']}")

        avg_score = sum(c["score"] for c in chunks[:3]) / len(chunks[:3]) if chunks else 0.0
        confidence = round(min(0.98, avg_score), 4)
        duration_ms = round(_now_ms() - t0, 2)

        brief = {
            "side": "CON (Minus)",
            "query_used": con_query,
            "points": points,
            "risk_score": confidence,
            "citations": [c["citation"] for c in chunks],
        }
        trace = {
            "agent": self.name,
            "attempt": attempt,
            "status": "completed",
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": f"Presented {len(points)} counter-argument(s) (Minus) citing {len(chunks)} source(s).",
            "details": brief,
        }
        return brief, chunks, trace


class JudgeAgent:
    """Presiding Judge: weighs Plus vs Minus, orders at most 1 retry if needed, and rules."""

    name = "JudgeAgent"

    def __init__(self, max_retries: int = 1) -> None:
        self.max_retries = max_retries

    def evaluate_and_rule(
        self,
        decision_topic: str,
        pro_brief: dict[str, Any],
        con_brief: dict[str, Any],
        merged_chunks: list[dict[str, Any]],
        attempt: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = _now_ms()
        pro_strength = float(pro_brief.get("strength_score", 0.0))
        con_risk = float(con_brief.get("risk_score", 0.0))

        # Check how well retrieved chunks actually cover the user's decision topic
        topic_cov = (
            max(
                compute_query_coverage(decision_topic, f"{c.get('section', '')} {c['content']}")
                for c in merged_chunks
            )
            if merged_chunks
            else 0.0
        )

        needs_more_evidence = (topic_cov < 0.50 or len(merged_chunks) < 2) and attempt <= self.max_retries
        confidence = round(0.50 * topic_cov + 0.50 * max(pro_strength, con_risk), 4)

        if topic_cov < 0.35 or not merged_chunks:
            verdict = "DEFER / INSUFFICIENT EVIDENCE"
            rationale = (
                "The local knowledge base does not contain sufficient grounded evidence on this topic. "
                "Add domain Markdown documents to data/docs/ before committing to this decision."
            )
        elif pro_strength >= con_risk + 0.06:
            verdict = "APPROVED (WITH GUARDRAILS)"
            rationale = (
                f"Supporting arguments outweigh identified risks ({pro_strength:.2f} vs {con_risk:.2f}) "
                "with strong knowledge base grounding. Proceed while enforcing the cited mitigations."
            )
        elif con_risk >= pro_strength + 0.08:
            verdict = "REJECTED / REDESIGN RECOMMENDED"
            rationale = (
                f"Opposing counsel demonstrated material risks/limitations ({con_risk:.2f} vs {pro_strength:.2f}). "
                "Address the cited failure modes before adoption."
            )
        else:
            verdict = "CONDITIONAL APPROVAL"
            rationale = (
                f"Both Plus ({pro_strength:.2f}) and Minus ({con_risk:.2f}) arguments carry comparable weight. "
                "Adopt only alongside the cited mitigations, bounded limits, and verification tests."
            )

        status = "retry_requested" if needs_more_evidence else "completed"
        summary = (
            f"Evidence coverage {topic_cov:.0%} insufficient; ordering 1 additional discovery pass."
            if needs_more_evidence
            else f"Verdict delivered: {verdict} (Pro {pro_strength:.2f} vs Con {con_risk:.2f})."
        )
        duration_ms = round(_now_ms() - t0, 2)

        ruling = {
            "verdict": verdict,
            "rationale": rationale,
            "pro_strength": round(pro_strength, 4),
            "con_risk": round(con_risk, 4),
            "topic_coverage": round(topic_cov, 4),
            "confidence": confidence,
            "should_retry": needs_more_evidence,
        }
        trace = {
            "agent": self.name,
            "attempt": attempt,
            "status": status,
            "duration_ms": duration_ms,
            "confidence": confidence,
            "summary": summary,
            "details": ruling,
        }
        return ruling, trace

    @staticmethod
    def render_verdict_markdown(
        decision_topic: str,
        pro_brief: dict[str, Any],
        con_brief: dict[str, Any],
        ruling: dict[str, Any],
        chunks: list[dict[str, Any]],
        retries_used: int,
    ) -> str:
        pro_lines = (
            [f"- {p}" for p in pro_brief.get("points", [])]
            if pro_brief.get("points")
            else ["- No strong supporting arguments found in the knowledge base."]
        )
        con_lines = (
            [f"- {p}" for p in con_brief.get("points", [])]
            if con_brief.get("points")
            else ["- No explicit risk arguments found in the knowledge base."]
        )
        source_lines = [
            f"- {c['citation']} — score `{c['score']:.3f}` (ML `{c['ml_score']:.3f}`)"
            for c in chunks
        ]

        return (
            "## Presiding Judge's Verdict\n"
            f"**Decision:** {ruling['verdict']}  \n"
            f"**Question Before the Court:** {decision_topic}\n\n"
            f"{ruling['rationale']}\n\n"
            "## Plus — ProLawyerAgent (Arguments For)\n"
            + "\n".join(pro_lines)
            + "\n\n"
            "## Minus — ConLawyerAgent (Arguments Against)\n"
            + "\n".join(con_lines)
            + "\n\n"
            "## Court Record & Weighing\n"
            f"- **Pro Strength Score:** `{ruling['pro_strength']:.2f}` | **Con Risk Score:** `{ruling['con_risk']:.2f}`\n"
            f"- **Topic Grounding Coverage:** `{round(ruling['topic_coverage'] * 100)}%`\n"
            f"- **Additional Discovery Pass:** {'1 bounded retry ordered by JudgeAgent.' if retries_used else 'Not required.'}\n\n"
            "## Cited Evidence\n"
            + ("\n".join(source_lines) if source_lines else "- No matching sources.")
            + "\n"
        )


class CourtOrchestrator:
    """Runs ProLawyerAgent + ConLawyerAgent -> JudgeAgent with bounded retry."""

    def __init__(self, retriever: MarkdownRetriever, max_retries: int = 1) -> None:
        self.retriever = retriever
        self.pro_lawyer = ProLawyerAgent(retriever)
        self.con_lawyer = ConLawyerAgent(retriever)
        self.judge = JudgeAgent(max_retries=max_retries)
        self.max_retries = max_retries

    @staticmethod
    def _merge_chunks(
        pro_chunks: list[dict[str, Any]],
        con_chunks: list[dict[str, Any]],
        extra_chunks: list[dict[str, Any]] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for label, group in [
            ("PRO (Plus)", pro_chunks),
            ("CON (Minus)", con_chunks),
            ("JUDGE (Discovery)", extra_chunks or []),
        ]:
            for item in group:
                cit = item["citation"]
                if cit not in merged:
                    copy_item = dict(item)
                    copy_item["matched_sub_queries"] = [label]
                    merged[cit] = copy_item
                else:
                    if label not in merged[cit]["matched_sub_queries"]:
                        merged[cit]["matched_sub_queries"].append(label)
                    if item["score"] > merged[cit]["score"]:
                        roles = merged[cit]["matched_sub_queries"]
                        updated = dict(item)
                        updated["matched_sub_queries"] = roles
                        merged[cit] = updated
        return sorted(
            merged.values(),
            key=lambda x: (x["score"], x["ml_score"]),
            reverse=True,
        )[:top_k]

    def run(self, query: str, top_k: int = 5) -> dict[str, Any]:
        start_ms = _now_ms()
        topic = query.strip()
        trace: list[dict[str, Any]] = []

        pro_brief, pro_chunks, pro_trace = self.pro_lawyer.argue(topic, top_k=max(3, top_k), attempt=1)
        trace.append(pro_trace)

        con_brief, con_chunks, con_trace = self.con_lawyer.argue(topic, top_k=max(3, top_k), attempt=1)
        trace.append(con_trace)

        merged = self._merge_chunks(pro_chunks, con_chunks, top_k=max(top_k, 5))
        ruling, judge_trace = self.judge.evaluate_and_rule(
            decision_topic=topic,
            pro_brief=pro_brief,
            con_brief=con_brief,
            merged_chunks=merged,
            attempt=1,
        )
        trace.append(judge_trace)

        retries_used = 0
        if ruling["should_retry"] and retries_used < self.max_retries:
            retries_used += 1
            extra = self.retriever.retrieve(topic, top_k=max(3, top_k))
            merged = self._merge_chunks(pro_chunks, con_chunks, extra_chunks=extra, top_k=max(top_k, 6))
            ruling, retry_judge_trace = self.judge.evaluate_and_rule(
                decision_topic=topic,
                pro_brief=pro_brief,
                con_brief=con_brief,
                merged_chunks=merged,
                attempt=2,
            )
            trace.append(retry_judge_trace)

        final_sources = merged[:top_k]
        synth_t0 = _now_ms()
        answer = self.judge.render_verdict_markdown(
            decision_topic=topic,
            pro_brief=pro_brief,
            con_brief=con_brief,
            ruling=ruling,
            chunks=final_sources,
            retries_used=retries_used,
        )
        trace.append(
            {
                "agent": "JudgeAgent",
                "attempt": retries_used + 1,
                "status": "synthesized",
                "duration_ms": round(_now_ms() - synth_t0, 2),
                "confidence": ruling["confidence"],
                "summary": f"Issued final verdict: {ruling['verdict']}.",
                "details": {
                    "phase": "verdict",
                    "verdict": ruling["verdict"],
                    "cited_count": len(final_sources),
                },
            }
        )

        total_duration_ms = round(_now_ms() - start_ms, 2)
        return {
            "query": topic,
            "mode": "court",
            "verdict": ruling["verdict"],
            "answer": answer,
            "sub_queries": [
                f"PRO (Plus): {pro_brief['query_used']}",
                f"CON (Minus): {con_brief['query_used']}",
            ],
            "sources": final_sources,
            "trace": trace,
            "overall_confidence": ruling["confidence"],
            "coverage_score": ruling["topic_coverage"],
            "retries_used": retries_used,
            "total_duration_ms": total_duration_ms,
        }
