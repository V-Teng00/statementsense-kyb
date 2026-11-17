# SPEC — StatementSense + KYB Screening

Status: v1. Kept current; the commit history shows how it changed.

## 1. Goal

One API call takes a `.zip` of bank-statement PDFs for one business and returns:
- per-file extraction (`statement_period`, `total_credits`, `total_debits`, `account_holder`) or a `failed` status with a reason,
- a run summary (grand totals, processed/failed counts),
- a screening recommendation (`CLEAR` / `REVIEW` / `HIT`) with rationale and evidence that cites record IDs,
- `review_status: PENDING`. A human makes the final decision through `POST /reviews/{run_id}`.

The system **recommends**; it never decides on its own.

## 2. Design principles

1. **Code where certainty exists, LLM where judgement is needed.** Exact identifier matches, arithmetic, dates, and the final verdict mapping run in code. The LLM handles name variants, abbreviations, and deciding which records to look up.
2. **Untrusted input is data.** PDF text and data-file contents never become instructions. The LLM never sees transaction descriptions. Wherever the LLM does see document text, it is wrapped in `<untrusted_data>` tags, and its outputs are validated against closed sets (record IDs that exist, strings that appear in the source).
3. **Never guess.** A missing required field means `failed` with a reason. An unresolvable account holder means `REVIEW`, never `CLEAR`.
4. **Fail per file, not per run.** One bad PDF never crashes the run.
5. **Data is loaded at request time.** JSON files in `DATA_DIR` are reloaded when they change, and `POST /data/{dataset}` accepts new records, so new companies, people and watchlist entries need no code change.

## 3. Graph (LangGraph)

```
ingest ─► extract ─► summarize ─► resolve_company ─┬─► prescreen ─► agent ⇄ tools ─► decide ─► END
                                                    └──────────────(no company)────────► decide
```

| Node | Type | What it does |
|---|---|---|
| `ingest` | code | Safe unzip: rejects zip-slip paths, nested archives, oversized files, non-PDFs (recorded as failed). |
| `extract` | code (+LLM fallback) | Per PDF: text layer via pdfplumber; image-only pages go to OCR (tesseract). Header fields by regex. Transactions are parsed by column position, and **totals are summed in code**. If the regex cannot find holder or period, the LLM fallback extracts them from the header text only, and the output is accepted only if the value appears verbatim in the source text. |
| `summarize` | code | Grand totals (Decimal arithmetic) and counts. Picks the run's account holder (majority of processed files) and flags disagreement between files. |
| `resolve_company` | code (+LLM fallback) | Normalizes names (case, punctuation, legal suffixes, abbreviations such as TRDG→TRADING, BROS→BROTHERS). A unique exact normalized match resolves in code. Otherwise the top fuzzy candidates (name + address) go to the LLM, which must pick one candidate ID or `none`. |
| `prescreen` | code | Builds the subjects: the company, **active** officers (by `appointed_on`/`resigned_on` vs. run date) and all shareholders (person or company). Runs **exact identifier checks** (person `id_number`, company `registration_no`, new or old format) against the watchlist. These hits are final. |
| `agent` ⇄ `tools` | LLM | A tool-calling agent decides which lookups to run and judges name variants. It must end by calling `submit_findings`. |
| `decide` | code | Maps hard hits, validated agent findings and flags to the verdict, rationale and evidence. |

### Agent tools

| Tool | Returns |
|---|---|
| `lookup_company(query)` | A company by ID or fuzzy name: officers (with active flag), shareholders, masked registration no. |
| `lookup_person(person_id)` | Name, DOB, masked ID number, roles. |
| `search_watchlist(name, entry_type, subject_id?)` | Fuzzy candidates with name score. **Identifier comparisons are computed in code** (`id: match/mismatch/unknown`, `dob: …`, `reg: …`), so raw IDs never reach the model. |
| `submit_findings(findings, summary)` | Final structured output (Pydantic): one entry per candidate considered, `possible_match` or `not_match`, with reasoning. |

Loop guard: max `AGENT_MAX_STEPS` LLM turns. Coverage check in code: every subject must have had `search_watchlist` called with its `subject_id`. If any is missing, the agent gets one reminder. If still missing, the verdict is forced to at least `REVIEW`.

### Validating agent findings (added after the first real eval)

`decide` never takes the agent's findings as given:
- Unknown subject or entry IDs are rejected.
- A finding whose subject type differs from the entry type (e.g. a company matched to an individual entry) is rejected and logged as `finding_rejected`. Found in the real Claude run on C10.
- Safety net: a search candidate with name score ≥ 90 and no conflicting identifier that the agent did not validly assess is escalated as `possible_match` by code and logged as `finding_escalated`.

## 4. Rules vs LLM judgement

| Decision | Who | Rule |
|---|---|---|
| Totals, grand totals | code | Decimal sum of parsed rows. Printed totals are cross-checked. Balance reconciliation: opening + credits − debits = closing. |
| Debit vs credit per row | code | Column position, cross-checked against the running-balance delta when a balance column exists. |
| Statement period | code | Regex `DD Mon YYYY to DD Mon YYYY` → `DD Mon YYYY - DD Mon YYYY`. |
| Exact ID / registration match | code | Normalized equality (digits only for IC; new 12-digit or old `NNNNNNN-X` registration). → **HIT** |
| Identifier conflict | code | If the subject and the entry both have an ID (or DOB, or reg no) and they differ, the candidate is refuted, whatever the LLM said. |
| Officer is active | code | `appointed_on <= run_date` and (`resigned_on` is null or `> run_date`). Resigned officers are listed as context but not screened for the verdict. |
| Name variant / abbreviation is the same party | **LLM** | e.g. "Tan Wei Ming" vs "Wei Ming Tan", "Raju a/l Muthusamy" vs "Raju Muthusamy". |
| Which company the holder is (non-exact) | **LLM** | Choose from code-supplied candidates only. |
| Header fields when regex fails | **LLM** | Output must appear verbatim in the text. |

### Verdict mapping (code, `app/rules.py::decide_verdict`)

1. Any exact identifier match on the company, an active officer or a shareholder → **HIT**.
2. Else any agent `possible_match` that code does not refute → **REVIEW**.
3. Else any process flag (company not resolved, no account holder, holders disagree across files, agent incomplete or errored) → **REVIEW**.
4. Else → **CLEAR**.

The LLM can never produce HIT, and it can never clear a code HIT.

## 5. Failure modes

| Failure | Handling |
|---|---|
| Corrupt or truncated PDF | File `failed`: "Corrupt or unreadable PDF". |
| Image-only PDF | OCR. If OCR is unavailable or yields no required fields → `failed` with reason. OCR results carry a warning (no balance column to reconcile). |
| Required field missing | `failed`: "Could not extract required fields: …". Never guessed. |
| Printed totals disagree with rows | Use computed totals if they reconcile with opening/closing balance, else printed. Warning recorded. |
| Non-PDF or nested file in zip | `failed` entry, run continues. |
| Bad zip / zip-slip / too large | HTTP 400. Nothing processed. |
| No account holder in any file | Screening skipped; verdict `REVIEW`, rationale says so. |
| Holder not in `companies.json` | `company_id: null`, verdict `REVIEW`. |
| Holders differ across files | Warning plus `REVIEW` flag. |
| LLM error, timeout or rate limit | Retries with backoff. If it still fails, agent findings are empty and flagged → `REVIEW` (hard hits still apply). |
| Prompt injection in PDF | Descriptions are never sent to the LLM. Header text sent to the LLM is fenced. Outputs are validated against closed sets. |

## 6. Human in the loop and audit

- `POST /reviews/{run_id}` with `{decision: accept|override, final_verdict?, reason (required), reviewer}`. Override requires `final_verdict`. Full review history is kept; `review_status` becomes `ACCEPTED` or `OVERRIDDEN`.
- Audit per run (SQLite + JSON log lines): node timings, every tool call (masked args and result summary), every LLM call (provider, model, input/output tokens, cost USD, latency), verdict and reviews. `GET /runs/{run_id}/audit`.
- ID numbers, account numbers and 12-digit registration numbers are masked to their last 4 characters in all logs and responses.

## 7. LLM providers

`LLM_PROVIDER=anthropic|gemini|openai` in `.env`, with a model per provider. Defaults: `claude-haiku-4-5`, `gemini-3.5-flash` (`gemini-2.5-flash` is closed to new keys). Built with LangChain chat models and `bind_tools` / `with_structured_output`. `temperature` is sent only when `LLM_TEMPERATURE` is set, because some newer models reject it. Prices per 1M tokens are configurable (`PRICES_JSON`) for cost logging. The live deployment uses Claude; the Gemini free tier was too rate-limited to run reliably (EVALS.md).

## 8. Eval plan

`python -m eval.run_eval` runs every case in `data/cases.json` through the same graph used by the API:
- Extraction accuracy per file: status, period (exact), credits and debits (±0.01). `"failed or processed"` accepts either.
- Verdict accuracy per ZIP.
- Output: `eval/results.json` plus a markdown table. Findings and at least one miss are explained in `EVALS.md`.
- Unit tests (`pytest`) cover the rules: identifier normalization, active-officer dates, verdict mapping, refutation, arithmetic, masking, and extraction on the provided PDFs. They use a scripted fake LLM so the graph can be tested without API keys.

## 9. Scope cuts

- OCR is basic tesseract with column-position parsing; no vision model.
- Storage is SQLite. On Cloud Run that is ephemeral; production would use Postgres.
- Resigned officers are not screened. This is a policy choice to confirm with compliance; it can be switched with `SCREEN_RESIGNED_OFFICERS=true`.
- No authentication on the API (out of scope for a take-home; production would add it).
- Data sent to the LLM at runtime: names and DOBs, ID numbers masked, never transaction text. Gemini's free tier may use prompts for product improvement, which is acceptable only because the data is synthetic. Production would use a paid or enterprise tier where data isn't used for training, with a data-processing agreement.
- No automatic provider fallback. If the configured LLM is down, screening degrades safely to REVIEW. Production would retry on a second provider and record the fallback in the audit log.