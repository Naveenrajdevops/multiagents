# Multi-Agent Research Assistant (`multi_agent_research`)

A complete, local web tool that orchestrates three specialized agents (**PlannerAgent**, **RetrieverAgent**, **CriticAgent**) over a local Markdown knowledge base, ranks chunks using a custom Scikit-Learn model (`models/ranker.joblib`), and persists full execution traces in SQLite through a single FastAPI gateway.

## Architecture

```
multi_agent_research/
├── data/
│   └── docs/                # Sample Markdown knowledge base (.md with ## headers)
├── models/
│   └── ranker.joblib        # Trained Scikit-Learn LogisticRegression pipeline
├── static/
│   └── index.html           # Single-file dark-mode HTML/CSS/JS dashboard
├── tests/
│   └── test_app.py          # Pytest suite (ML, retrieval, agents, SQLite, API)
├── ml.py                    # 4 normalized ranking features + model helpers
├── train_model.py           # Synthetic dataset generator & model trainer
├── retriever.py             # ## heading chunker + ML hybrid retrieval & citations
├── agents.py                # Planner -> Retriever -> Critic (max_retries = 1)
├── db.py                    # Parameterized SQLite persistence (research.db)
├── main.py                  # Single FastAPI gateway (UI + /api/* endpoints)
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
cd multi_agent_research

# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and save the custom Scikit-Learn ranker
python train_model.py

# 3. Run the verification test suite
pytest -v

# 4. Launch the single FastAPI gateway (or double-click run_dev.bat / run .\run_dev.ps1)
uvicorn main:app --reload --port 8000
```

Open **http://multi-agent-assistant.localhost:8000/** or **http://localhost:8000** in your browser.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-file dark-mode UI (`static/index.html`) |
| `GET` | `/api/health` | Server status, model load status, doc/chunk counts, DB status |
| `GET` | `/api/docs` | Lists indexed Markdown knowledge base files and sections |
| `POST` | `/api/research` | Validates `{"query": "...", "top_k": 5}`, runs agents, logs trace to SQLite |
| `GET` | `/api/runs` | Lists historical research runs from SQLite |
| `GET` | `/api/runs/{run_id}` | Fetches full answer, trace steps, and ranked chunks for a run |
| `DELETE` | `/api/runs/{run_id}` | Deletes a run and its cascading traces/chunks |

## ML Ranking Features (`ml.py`)

For each `(query, chunk)` pair, four normalized features in `[0.0, 1.0]` are extracted:

- **`query_coverage`** — fraction of unique informative query tokens matched in the chunk.
- **`tfidf_cosine`** — TF-IDF cosine similarity between query and chunk.
- **`info_density`** — unique informative token ratio adjusted for passage length.
- **`norm_position`** — normalized structural position within the source document.

## Adding Knowledge

Drop any `.md` file with `## Section Heading` blocks into `data/docs/` and restart the server. Citations are automatically formatted as `[filename.md § Section]`.
