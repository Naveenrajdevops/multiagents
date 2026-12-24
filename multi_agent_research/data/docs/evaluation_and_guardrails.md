# Evaluation, Feature Engineering, and Guardrails

## Relevance Feature Engineering
Custom machine learning rankers benefit from interpretable, normalized features scaled to the `[0.0, 1.0]` interval. Four high-signal features for chunk ranking are `query_coverage` (fraction of unique informative query tokens present in the chunk), `tfidf_cosine` (lexical vector similarity across the corpus), `info_density` (proportion of unique content-bearing words relative to total length), and `norm_position` (relative structural location within the parent document).

Interpretable features make model debugging straightforward. Inspecting logistic regression coefficients reveals whether the ranker appropriately emphasizes lexical match and topical coverage while treating document position as a mild structural tie-breaker rather than a dominant bias.

## Offline Verification and Regression Testing
Reliable research tools pair algorithmic modules with automated pytest suites that validate every layer of the stack. Unit tests verify feature normalization bounds, deterministic chunking with exact citations, retry loop termination guarantees, and parameterized SQLite persistence.

Integration tests exercise the FastAPI gateway end-to-end using an HTTP test client to confirm health reporting, schema validation (rejecting blank or malformed queries), run history retrieval, and full cited response payloads. Keeping the model lightweight with Joblib serialization ensures tests execute in seconds.

## Safety and Input Guardrails
Even local research assistants must enforce strict input validation and output escaping. Backend endpoints validate query length and reject empty strings via Pydantic models, while database layers strictly use parameterized SQL placeholders to prevent injection attacks regardless of query characters.

On the frontend, Markdown rendering must escape raw HTML before applying formatting transforms for headings, lists, bold text, and clickable citation badges. Combining backend validation, SQL parameterization, and safe frontend rendering ensures robust local operation.
