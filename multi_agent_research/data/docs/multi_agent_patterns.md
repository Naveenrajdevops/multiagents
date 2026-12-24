# Multi-Agent Orchestration Patterns

## Planner-Retriever-Critic Pattern
The Planner-Retriever-Critic pattern decomposes complex research questions into specialized, auditable roles. Rather than asking a single monolithic step to search and answer at once, a `PlannerAgent` breaks the question into 2 to 4 focused sub-queries, a `RetrieverAgent` gathers and deduplicates cited evidence for each sub-query, and a `CriticAgent` inspects evidence coverage before synthesizing the final response.

Separating planning, retrieval, and critique provides modularity and clear debugging boundaries. Each agent produces a structured trace event containing its input, output, confidence score, and wall-clock execution latency, making bottlenecks and retrieval gaps immediately visible in execution logs.

## Query Decomposition Strategies
Complex user questions often combine multiple intents, comparisons, or procedural steps in a single sentence. Effective query decomposition splits compound questions on logical conjunctions, contrast markers (such as "vs" or "compared to"), and clause boundaries while preserving domain keywords.

For short or ambiguous queries, the planner can expand coverage by forming targeted sub-queries covering core definitions, implementation mechanics, and practical trade-offs. Bounding the number of sub-queries to between 2 and 4 balances comprehensive evidence gathering against latency and retrieval noise.

## Self-Correction and Bounded Retry Loops
An autonomous `CriticAgent` evaluates whether retrieved chunks satisfy every planned sub-query by measuring term coverage and top relevance scores. If coverage falls below a configurable threshold, the critic identifies uncovered terms or missing aspects and formulates a refined query to close the gap.

Bounding self-correction to a strict retry budget (such as `max_retries = 1`) guarantees predictable latency and prevents runaway looping on unanswerable queries. After the single refinement pass, the critic merges newly retrieved chunks with prior evidence, removes duplicates, and synthesizes the strongest grounded answer available.

## Traceability and Observability
Production multi-agent systems persist complete execution traces rather than only returning final text. Storing run metadata, per-agent trace steps, and ranked retrieved chunks in a relational database such as SQLite enables historical inspection, regression analysis, and side-by-side quality comparisons.

Each trace entry should record the agent name, attempt number, status, execution duration in milliseconds, confidence score, and a human-readable summary alongside structured details. Persisting parameterized SQL records ensures safe auditing against malformed or adversarial user queries.

## Single-Gateway Deployment
Serving the frontend dashboard and backend API endpoints from a single FastAPI gateway eliminates cross-origin resource sharing (CORS) configuration friction and simplifies local execution. The gateway loads trained machine learning artifacts (such as `ranker.joblib`) once during application lifespan startup so every request benefits from low-latency in-memory scoring.

Health endpoints should report both server availability and model load status, while research endpoints validate inputs with strict Pydantic schemas. Exposing historical runs over REST lets the user interface reload previous investigations, citation badges, and agent timelines on demand.
