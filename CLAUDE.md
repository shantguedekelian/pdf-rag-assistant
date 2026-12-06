# CLAUDE.md

## Project
PDF Q&A app (RAG). Users upload PDFs, ask questions, and get answers grounded in the PDF text with page citations. The project includes a reproducible evaluation harness; the eval results are a core deliverable, not an afterthought.

Owner is a data science student building this as a portfolio project. Keep the code readable, tested, and easy to explain in an interview.

## Stack
- Python 3.12, dependencies managed with **uv** (`uv add`, `uv sync`, `uv run`). Do not use pip or requirements.txt.
- LLM: **Gemini API** via the `google-genai` SDK. Model name comes from the `GEMINI_MODEL` env var, never hardcoded.
- Embeddings: **local sentence-transformers** (default `all-MiniLM-L6-v2`, configurable). No embeddings API.
- Vector store: **Chroma**, one collection per upload/session.
- PDF extraction: PyMuPDF (`pymupdf`).
- UI: **Streamlit**, deployed on Streamlit Cloud.
- Tests: **pytest**. CI: **GitHub Actions**.

## Layout
```
src/pdfqa/
  ingest.py      # PDF -> page-tagged text -> chunks
  embed.py       # sentence-transformers wrapper
  store.py       # Chroma collection create/query/delete
  retrieve.py    # top-k retrieval
  generate.py    # prompt building + Gemini call
  pipeline.py    # ties the steps together (ask(question, collection) -> Answer)
app.py           # Streamlit UI only; no business logic
eval/
  benchmark_pdfs/   # 3-5 public PDFs (10-Ks, papers, a policy doc)
  questions.jsonl   # 25-30 Qs: question, expected_answer, source_pdf, source_page, answerable
  run_eval.py       # runs pipeline over questions, writes results/
  results/          # metrics tables per run (committed)
tests/
.github/workflows/ci.yml
```

## Commands
- Install: `uv sync`
- Run app: `uv run streamlit run app.py`
- Tests: `uv run pytest`
- Eval: `uv run python eval/run_eval.py --chunk-size 500 --top-k 5`
- Type check: `uv run pyright` (or mypy, whichever is configured in pyproject)

## Code conventions
- Type hints on every function signature and dataclass; no untyped public functions.
- Small pure functions where possible (chunking, prompt building) so they are unit-testable without network calls.
- Use dataclasses or pydantic for `Chunk`, `Answer`, `EvalResult`.
- Every chunk keeps metadata: `source_file`, `page` (1-indexed), `chunk_id`.
- Keep `app.py` thin: it calls `pipeline.ask(...)` and renders.

## Behavior requirements
- The prompt must instruct the model to answer only from the provided context, cite pages as `(p. N)`, and say "I don't know" when the context lacks the answer.
- Handle scanned PDFs with no extractable text: show a clear message, do not crash.
- Enforce upload limits (max file size and max pages, set in config).
- Uploaded files are processed in memory/temp storage and deleted at session end. Say this in the README.
- Per-session rate limit on questions to protect the API budget.
- Support a demo mode with pre-loaded benchmark PDFs so visitors can try it without uploading.

## Evaluation (deliverable)
- Metrics: **retrieval hit rate@k** (correct page in top k) and **answer correctness** (LLM judge vs expected answer, via Gemini; spot-check a sample by hand and note agreement).
- Include unanswerable questions (`answerable: false`) and report how often the model correctly abstains.
- Run experiments that change one variable at a time (chunk size, overlap, top-k, embedding model). Save each run's metrics under `eval/results/` and summarize in a README table.
- Never tune on the questions and then report that number as the final score without saying so. Keep a held-out subset of questions if tuning.

## Testing and CI
- Unit tests: chunking (sizes, overlap, page metadata), prompt building, retrieval ordering with a tiny fixture PDF, abstain handling.
- Mock the Gemini client in tests; tests must not need network access or an API key.
- CI (`.github/workflows/ci.yml`): on every push and PR, install with uv, run ruff-free checks only if configured, run type checker, run `uv run pytest`.

## Secrets and config
- `GEMINI_API_KEY` and `GEMINI_MODEL` come from env vars (`.env` locally, Streamlit secrets in deployment). Never commit keys. Provide `.env.example`.
- Add `.env`, `.venv`, `chroma/`, and uploaded files to `.gitignore`.

## Working agreements
- Build in small steps and run tests after each: ingest -> store/retrieve -> generate -> UI -> eval -> deploy.
- Ask before adding a new dependency or changing the stack above.
- Keep the README honest: report real eval numbers, list known limitations (tables, multi-column layouts, scanned PDFs).
- Commit messages: short, imperative.

## Free-tier constraints
- Gemini free tier has strict rate and daily limits. All Gemini calls go through one wrapper in `generate.py` with retry + exponential backoff on 429/503 errors.
- `run_eval.py` must throttle requests (configurable `--rpm`), cache every model response and judge result on disk keyed by (question, config), and resume from the cache so an interrupted run doesn't redo calls.
- App shows a clear "daily quota reached, try demo mode or come back later" message instead of crashing.
- README must note that uploads go to a free-tier API and shouldn't contain sensitive documents.
