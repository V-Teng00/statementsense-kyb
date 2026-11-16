"""Run every case in data/cases.json through the same pipeline the API uses.

    python -m eval.run_eval                 # real LLM from .env
    python -m eval.run_eval --fake          # scripted fake LLM (no API key; pipeline sanity check)
    python -m eval.run_eval --sleep 30       # pause between cases (Gemini free-tier rate limits)
    python -m eval.run_eval --cases C05 C08 # subset

Writes eval/results.json and prints a markdown report.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.data_store import DataStore  # noqa: E402
from app.graph import run_pipeline  # noqa: E402
from app.store import RunStore  # noqa: E402


def check_file(exp: dict, got: dict) -> dict:
    res = {"file_name": exp["file_name"], "expected_status": exp["status"],
           "got_status": got.get("status") if got else "missing", "error": (got or {}).get("error")}
    if not got:
        res["ok"] = False
        return res
    if exp["status"] == "failed or processed":
        res["ok"] = got["status"] in ("failed", "processed")
        return res
    if exp["status"] == "failed":
        res["ok"] = got["status"] == "failed"
        return res
    d = got.get("data") or {}
    res["fields"] = {
        "status": got["status"] == "processed",
        "statement_period": d.get("statement_period") == exp["statement_period"],
        "total_credits": d.get("total_credits") is not None and abs(d["total_credits"] - exp["total_credits"]) <= 0.01,
        "total_debits": d.get("total_debits") is not None and abs(d["total_debits"] - exp["total_debits"]) <= 0.01,
    }
    res["got"] = d
    res["ok"] = all(res["fields"].values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    args = ap.parse_args()

    cases = json.loads((settings.DATA_DIR / "cases.json").read_text())
    if args.cases:
        cases = [c for c in cases if c["case_id"] in args.cases]
    data = DataStore(settings.DATA_DIR)
    runs = RunStore(Path(tempfile.mkdtemp()) / "eval.db")
    llm = "auto"
    if args.fake:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_llm import FakeAgentLLM
        llm = FakeAgentLLM()

    rows, file_ok, file_n, field_ok, field_n, verdict_ok = [], 0, 0, 0, 0, 0
    total_cost, total_in, total_out = 0.0, 0, 0
    for i, case in enumerate(cases):
        if i and args.sleep:
            time.sleep(args.sleep)
        zip_bytes = (ROOT / case["zip_file"]).read_bytes()
        out = run_pipeline(zip_bytes, data, runs, llm=llm)
        resp, m = out["response"], out["metrics"]
        got_files = {f["file_name"]: f for f in resp["files"]}
        checks = [check_file(e, got_files.get(e["file_name"])) for e in case["expected_files"]]
        for c in checks:
            file_n += 1
            file_ok += c["ok"]
            for v in c.get("fields", {}).values():
                field_n += 1
                field_ok += v
        v_ok = resp["screening"]["verdict"] == case["expected_verdict"]
        verdict_ok += v_ok
        total_cost += m["cost_usd"]
        total_in += m["input_tokens"]
        total_out += m["output_tokens"]
        rows.append({"case_id": case["case_id"], "expected_verdict": case["expected_verdict"],
                     "got_verdict": resp["screening"]["verdict"], "verdict_ok": v_ok,
                     "rationale": resp["screening"]["rationale"], "evidence": resp["screening"]["evidence"],
                     "company_id": resp["screening"]["company_id"], "files": checks,
                     "flags": m["flags"], "findings": m["findings"], "tool_calls": len(m["tool_calls"]),
                     "llm_calls": m["llm_calls"], "tokens": [m["input_tokens"], m["output_tokens"]],
                     "cost_usd": m["cost_usd"], "latency_ms": m["latency_ms"]})
        print(f"{case['case_id']}: verdict {resp['screening']['verdict']:6} (expected {case['expected_verdict']:6}) "
              f"{'OK ' if v_ok else 'MISS'} | files {sum(c['ok'] for c in checks)}/{len(checks)} | "
              f"{m['latency_ms']} ms | ${m['cost_usd']:.4f}", flush=True)

    model = "fake-llm" if args.fake else settings.model_name()
    report = {"provider": "fake" if args.fake else settings.LLM_PROVIDER, "model": model,
              "file_accuracy": f"{file_ok}/{file_n}", "field_accuracy": f"{field_ok}/{field_n}",
              "verdict_accuracy": f"{verdict_ok}/{len(cases)}", "total_cost_usd": round(total_cost, 4),
              "total_tokens": [total_in, total_out], "cases": rows}
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"\n## Eval — {report['provider']} / {model}\n")
    print(f"- Extraction, per file (all fields correct): **{report['file_accuracy']}**")
    print(f"- Extraction, per field (processed files): **{report['field_accuracy']}**")
    print(f"- Verdict accuracy: **{report['verdict_accuracy']}**")
    print(f"- Tokens in/out: {total_in}/{total_out}, cost: ${total_cost:.4f}\n")
    print("| Case | Expected | Got | OK | Files OK | Rationale |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['case_id']} | {r['expected_verdict']} | {r['got_verdict']} | {'✅' if r['verdict_ok'] else '❌'} | "
              f"{sum(c['ok'] for c in r['files'])}/{len(r['files'])} | {r['rationale'][:140]} |")


if __name__ == "__main__":
    main()
