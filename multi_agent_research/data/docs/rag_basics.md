# Retrieval-Augmented Generation (RAG) Basics

## Architecture Overview
Retrieval-Augmented Generation (RAG) combines a non-parametric document retrieval step with a synthesis or language generation stage. Instead of relying solely on memorized parameters, the system fetches grounded text passages from an external knowledge base at query time and injects them into the reasoning context. This separation allows teams to update facts simply by editing or adding Markdown documents without retraining any model.

A canonical RAG pipeline has two phases: offline ingestion and online querying. During offline ingestion, source documents are normalized, split into semantic chunks, and indexed for lexical or vector search. During online querying, the user's question is transformed into one or more search queries, top-ranked passages are retrieved with provenance metadata, and the final answer is synthesized with explicit inline citations.

## Chunking Strategies
Effective chunking preserves semantic coherence while keeping passage sizes compact enough for accurate relevance scoring. Splitting Markdown documents on `##` section headers is a reliable structural chunking strategy because each heading typically captures a single focused concept. Unlike naive fixed-character slicing, heading-based chunking avoids cutting sentences or formulas in half.

Metadata attached to each chunk should include the source filename, exact section title, relative position within the document, and a stable citation key such as `[filename.md § Section]`. When sections grow very long, recursive paragraph splitting or overlapping sliding windows (typically 10% to 15% token overlap) prevent boundary facts from being lost between adjacent chunks.

## Hybrid Retrieval and Reranking
Pure keyword search (BM25 or TF-IDF) excels at exact terminology, error codes, and acronyms, while learned rankers and dense embeddings capture broader relevance signals. Hybrid retrieval merges lexical similarity with feature-based machine learning reranking to reduce false positives and improve top-K precision.

A lightweight Scikit-Learn reranker can score each `(query, chunk)` pair using normalized features: query term coverage, TF-IDF cosine similarity, information density, and normalized section position. Deduplicating candidates by document section before returning the top-K chunks ensures diverse coverage across the knowledge base rather than repeating redundant snippets.

## Grounding and Citation Discipline
Faithful grounding requires every factual claim in the generated answer to be traceable to a retrieved chunk. Inline citations using the `[filename.md § Section]` convention let human reviewers verify answers rapidly and spot unsupported claims or hallucinations immediately.

When the retrieved evidence does not fully answer the user's question, a grounded system should explicitly state what information is missing rather than fabricating details. Tracking retrieval confidence scores alongside exact source excerpts provides a clear audit trail for downstream evaluation and compliance reviews.

## Failure Modes and Mitigations
Common RAG failure modes include vocabulary mismatch (the query uses different phrasing than the document), overly narrow retrieval (missing complementary sections), and noisy top-K results (low-density boilerplate outranking technical facts). Query decomposition and iterative refinement mitigate vocabulary mismatch by exploring alternative phrasings.

To prevent low-density chunks from dominating rankings, retrieval pipelines penalize repetitive filler text and reward unique informative tokens via an information density feature. Monitoring coverage metrics and enforcing a bounded retry budget ensures the pipeline recovers from initial retrieval gaps without entering infinite loops.
