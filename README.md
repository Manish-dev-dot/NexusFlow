# NexusFlow

A zero-cost, stateful multi-agent research and self-correcting code execution engine built with Python 3.11+, LangGraph (`StateGraph`), FastAPI, Pydantic v2, ChromaDB (`PersistentClient`), `sentence-transformers` (`all-MiniLM-L6-v2`), and `duckduckgo-search`.

## Architecture

- **Planner (`app/graph/nodes.py`)**: Queries local ChromaDB vector memory for relevant prior findings and generates a structured `ExecutionPlan`.
- **Researcher (`app/graph/nodes.py`, `app/tools/web_search.py`)**: Runs asynchronous DuckDuckGo searches, fetches and cleans page text via `httpx` + `BeautifulSoup4` (with snippet fallback), structures `ResearchFindings`, and persists them locally to ChromaDB.
- **Coder (`app/graph/nodes.py`)**: Generates a self-contained Python verification script (`CodeSubmission`). On retry (`retry_count > 0`), analyzes previous `stderr` tracebacks to patch bugs.
- **Executor (`app/graph/nodes.py`, `app/tools/sandbox.py`)**: Executes generated Python scripts in an isolated temporary directory with a stripped environment, strict `SANDBOX_TIMEOUT_SECONDS = 15` timeout, and optional Docker isolation.
- **Cyclic Self-Correction (`app/graph/workflow.py`)**: Routes `executor` failures back to `coder` while `retry_count < MAX_CODE_RETRIES` (`3`), persisting state in SQLite (`checkpoints.db`).
- **Synthesizer & Live Trace UI (`app/main.py`, `static/index.html`)**: Streams real-time LangGraph node transitions over Server-Sent Events (`POST /api/run/stream`) to a single-page trace console at `/`.

## Quick Start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

2. Configure your free-tier LLM provider:

```bash
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY (Gemini) or GROQ_API_KEY (Groq)
```

3. Run the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in your browser.

4. Run the self-correction verification tests:

```bash
pytest -v
```
