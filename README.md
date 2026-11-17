# StatementSense + KYB Screening

An API that reads a business's bank-statement PDFs (one `.zip`), extracts the period, totals and account holder, then screens the company, its active directors and its shareholders against a watchlist. It returns `CLEAR / REVIEW / HIT` with evidence. A human makes the final call through the review endpoint.

Design: [SPEC.md](SPEC.md) · Results: [EVALS.md](EVALS.md) · AI tools: [AI_USAGE.md](AI_USAGE.md)

## Test URL

`https://statementsense-kyb-791106801325.us-central1.run.app` · Swagger: `/docs` · Review screen: `/review` · Health: `/health`

## LangGraph flow

```
            ┌────────┐   ┌─────────┐   ┌───────────┐   ┌─────────────────┐
 ZIP ──────►│ ingest │──►│ extract │──►│ summarize │──►│ resolve_company │
            └────────┘   └─────────┘   └───────────┘   └────────┬────────┘
             safe unzip   PDF→fields    grand totals            │
                          (code; OCR)   holder check   no company found
                                                                │──────────────┐
                                                                ▼              │
                                                        ┌───────────┐          │
                                                        │ prescreen │          │
                                                        └─────┬─────┘          │
                                         exact ID / reg → HIT │ (code)         │
                                                              ▼                │
                                     ┌──────────┐      ┌───────────┐           │
                                     │  tools   │◄────►│   agent   │ (LLM)     │
                                     └──────────┘      └─────┬─────┘           │
                  lookup_company, lookup_person,             │ submit_findings │
                  search_watchlist, submit_findings          ▼                 │
                                                       ┌──────────┐            │
                                                       │  decide  │◄───────────┘
                                                       └────┬─────┘
                                  validate findings, refute, │ (code)
                                  escalate, decide_verdict   ▼
                                                  JSON + review_status: PENDING
```

Code decides wherever there is proof (identifiers, dates, arithmetic). The LLM only judges whether differently written names are the same party, and code validates every answer it gives.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# OCR (optional, for scanned PDFs): install tesseract
#   macOS: brew install tesseract   Ubuntu: apt install tesseract-ocr   Windows: UB-Mannheim installer, add to PATH
cp .env.example .env        # set LLM_PROVIDER and the matching API key
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for Swagger, or http://localhost:8000/review for the review screen.

## API

```bash
# 1. Analyse a zip
curl -F "file=@statements/C05.zip" http://localhost:8000/runs

# 2. Human decision (reason mandatory; override needs final_verdict)
curl -X POST http://localhost:8000/reviews/<run_id> -H "Content-Type: application/json" \
  -d '{"decision":"override","final_verdict":"HIT","reason":"Passport copy confirms identity","reviewer":"wt"}'

# 3. Audit log: tool calls, model, tokens, cost, latency, verdict, review
curl http://localhost:8000/runs/<run_id>/audit

# 4. New reference data (no code change, no restart)
curl -X POST http://localhost:8000/data/watchlist -H "Content-Type: application/json" -d @new_entries.json
```

`dataset` is `companies`, `people` or `watchlist`. Records are upserted by `company_id`, `person_id` or `entry_id`. You can also drop new JSON files into `DATA_DIR`; they are re-read when they change.

## Switch LLM

`.env`: `LLM_PROVIDER=anthropic` (needs `ANTHROPIC_API_KEY`) or `LLM_PROVIDER=gemini` (needs `GOOGLE_API_KEY`). Models are set with `ANTHROPIC_MODEL` (default `claude-haiku-4-5`) / `GEMINI_MODEL` (default `gemini-3.5-flash`). `LLM_TEMPERATURE` is optional and only sent when set (some newer models reject it). The live deployment uses Claude; the Gemini free tier is rate-limited (see EVALS.md).

## Tests and evals

```bash
pytest -q                                  # 39 tests, no API key needed
python -m eval.run_eval                    # real LLM
python -m eval.run_eval --sleep 60          # Gemini free tier
```

## Deploy (Cloud Run)

```bash
gcloud run deploy statementsense --source . --region asia-southeast1 --allow-unauthenticated \
  --set-env-vars LLM_PROVIDER=anthropic,ANTHROPIC_MODEL=claude-haiku-4-5 \
  --set-secrets ANTHROPIC_API_KEY=anthropic-key:latest
```

Render or Railway also work: point them at the Dockerfile and set the same environment variables. Never commit `.env`.

## Layout

```
app/
  main.py         FastAPI endpoints + review screen
  graph.py        LangGraph pipeline (nodes, agent loop, routing)
  pdf_extract.py  text / OCR -> header fields + transaction rows; totals in code
  rules.py        deterministic rules: active officers, exact ID/reg hits, refutation, verdict mapping
  matching.py     name normalization (abbreviations, bin/binti/a/l), fuzzy scores, ID/reg comparison
  tools.py        agent tools: lookup_company, lookup_person, search_watchlist, submit_findings
  llm.py          provider factory (anthropic/gemini/openai), token + cost accounting
  data_store.py   reference data, hot reload + upsert
  store.py        SQLite runs / reviews / audit
  masking.py      ID masking (last 4 chars)
eval/run_eval.py  eval runner
tests/            unit + end-to-end tests (scripted fake LLM)
```