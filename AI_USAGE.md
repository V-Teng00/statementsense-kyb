# AI_USAGE

## Tools used

| Tool | Used for |
|---|---|
| Claude (claude.ai, Claude Opus 5.5) | Analysing the data pack (spotting the traps per case), drafting SPEC.md, generating the first version of the code, tests and eval script, drafting EVALS.md |

## How it was used

- I gave the brief and the data pack. The AI inspected the PDFs and JSON, and proposed the design: rules in code, LLM only for name variants and company choice, verdict mapping in code.
- I reviewed every module. Decisions I made or confirmed:
  - Totals always computed in code. Printed totals are only a cross-check.
  - The scanned C05 October statement is marked `failed` rather than guessed (see EVALS.md).
  - Resigned officers are not screened (configurable).
  - The LLM never sees transaction descriptions (prompt-injection defence for C08).
- `tests/fake_llm.py` is a scripted stand-in used only for tests and `eval --fake`. It is not part of the production path.

## Runtime LLMs (inside the product)

- Anthropic Claude (`claude-haiku-4-5`) and Google Gemini (`gemini-3.5-flash`, free tier), switchable via `LLM_PROVIDER` in `.env`. OpenAI is supported by the factory but not tested.
