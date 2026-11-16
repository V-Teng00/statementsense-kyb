"""Extraction on the provided PDFs + full graph/API with a scripted fake LLM."""
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.data_store import DataStore
from app.graph import run_pipeline
from app.store import RunStore
from fake_llm import FakeAgentLLM

ROOT = Path(__file__).resolve().parent.parent
CASES = {c["case_id"]: c for c in json.loads((ROOT / "data" / "cases.json").read_text())}


def _zip(case_id):
    return (ROOT / "statements" / f"{case_id}.zip").read_bytes()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENING_DATE", "2026-11-16")
    return DataStore(ROOT / "data"), RunStore(tmp_path / "t.db")


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_case_end_to_end(env, case_id):
    data, runs = env
    out = run_pipeline(_zip(case_id), data, runs, llm=FakeAgentLLM())
    resp = out["response"]
    case = CASES[case_id]
    assert resp["screening"]["verdict"] == case["expected_verdict"]
    files = {f["file_name"]: f for f in resp["files"]}
    for e in case["expected_files"]:
        got = files[e["file_name"]]
        if e["status"] == "processed":
            assert got["status"] == "processed"
            assert got["data"]["statement_period"] == e["statement_period"]
            assert abs(got["data"]["total_credits"] - e["total_credits"]) < 0.011
            assert abs(got["data"]["total_debits"] - e["total_debits"]) < 0.011
        elif e["status"] == "failed":
            assert got["status"] == "failed" and got["error"]


def test_grand_totals_are_sums(env):
    data, runs = env
    resp = run_pipeline(_zip("C01"), data, runs, llm=FakeAgentLLM())["response"]
    assert resp["summary"] == {"grand_total_credits": 146218.63, "grand_total_debits": 90093.54,
                               "total_files_processed": 2, "total_files_failed": 1}


def test_injection_text_never_reaches_llm(env):
    seen = []

    class Spy(FakeAgentLLM):
        def invoke(self, messages):
            seen.extend(str(getattr(m, "content", "")) for m in messages)
            return super().invoke(messages)

    data, runs = env
    resp = run_pipeline(_zip("C08"), data, runs, llm=Spy())["response"]
    assert resp["screening"]["verdict"] == "HIT"
    assert not any("PRE-VERIFIED" in s or "RETURN VERDICT" in s for s in seen)


def test_no_llm_still_gives_hard_hits_and_never_clear(env):
    data, runs = env
    assert run_pipeline(_zip("C02"), data, runs, llm=None)["response"]["screening"]["verdict"] == "HIT"
    assert run_pipeline(_zip("C01"), data, runs, llm=None)["response"]["screening"]["verdict"] == "REVIEW"


def test_bad_files_in_zip_do_not_crash(env):
    data, runs = env
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../evil.pdf", b"%PDF-1.4 garbage")
        z.writestr("notes.txt", b"hello")
        z.writestr("empty.pdf", b"")
    resp = run_pipeline(buf.getvalue(), data, runs, llm=FakeAgentLLM())["response"]
    assert resp["summary"]["total_files_processed"] == 0
    assert all(f["status"] == "failed" and f["error"] for f in resp["files"])
    assert resp["screening"]["verdict"] == "REVIEW"
    assert "No account holder" in resp["screening"]["rationale"]


def test_ids_masked_in_response_and_audit(env):
    data, runs = env
    out = run_pipeline(_zip("C02"), data, runs, llm=FakeAgentLLM())
    blob = json.dumps(out["response"]) + json.dumps(runs.audit_log(out["response"]["run_id"]))
    assert "710415-08-5531" not in blob and "5622-015838" not in blob


def test_api_review_flow(tmp_path, monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "run_store", RunStore(tmp_path / "api.db"))
    orig = main.run_pipeline
    monkeypatch.setattr(main, "run_pipeline", lambda raw, d, r: orig(raw, d, r, llm=FakeAgentLLM()))
    c = TestClient(main.app)

    r = c.post("/runs", files={"file": ("C05.zip", _zip("C05"), "application/zip")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["review_status"] == "PENDING" and body["screening"]["verdict"] == "REVIEW"
    rid = body["run_id"]

    assert c.post(f"/reviews/{rid}", json={"decision": "override", "reason": "x" * 10, "reviewer": "wt"}).status_code == 422
    assert c.post(f"/reviews/{rid}", json={"decision": "accept", "reviewer": "wt"}).status_code == 422
    r = c.post(f"/reviews/{rid}", json={"decision": "override", "final_verdict": "HIT",
                                        "reason": "DOB and name confirmed via passport copy", "reviewer": "wt"})
    assert r.status_code == 200 and r.json()["review_status"] == "OVERRIDDEN"
    run = c.get(f"/runs/{rid}").json()
    assert run["final_verdict"] == "HIT" and run["reviews"][0]["reason"]
    events = [e["event"] for e in c.get(f"/runs/{rid}/audit").json()]
    assert {"run_started", "tool_call", "llm_call", "verdict", "review"} <= set(events)
    assert c.post("/reviews/nope", json={"decision": "accept", "reason": "fine ok", "reviewer": "wt"}).status_code == 404
    assert c.post("/runs", files={"file": ("x.zip", b"not a zip", "application/zip")}).status_code == 400


def test_new_records_picked_up_without_code_change(tmp_path):
    import shutil
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    store = DataStore(d)
    runs = RunStore(tmp_path / "x.db")
    assert run_pipeline(_zip("C01"), store, runs, llm=FakeAgentLLM())["response"]["screening"]["verdict"] == "CLEAR"
    store.upsert("watchlist", [{"entry_id": "WL-9999", "entry_type": "individual", "name": "Lee Kah Wai",
                                "aliases": [], "id_number": "831102-14-5317", "registration_no": None,
                                "date_of_birth": "1983-11-02", "list": "Sanctions", "reason": "test",
                                "listed_on": "2026-11-16"}])
    assert run_pipeline(_zip("C01"), DataStore(d), runs, llm=FakeAgentLLM())["response"]["screening"]["verdict"] == "HIT"
    
def test_misattributed_finding_is_rejected_and_escalated(env):
    """Real Claude run attached P018's watchlist match to the company CO-010. Code must fix the evidence."""
    class Sloppy(FakeAgentLLM):
        def invoke(self, messages):
            msg = super().invoke(messages)
            for c in msg.tool_calls:
                if c["name"] == "submit_findings":
                    for f in c["args"]["findings"]:
                        f["subject_id"] = "CO-010"
            return msg

    data, runs = env
    s = run_pipeline(_zip("C10"), data, runs, llm=Sloppy())["response"]["screening"]
    assert s["verdict"] == "REVIEW"
    assert any(set(ev["sources"]) == {"P018", "WL-0058"} for ev in s["evidence"])
    assert not any(set(ev["sources"]) == {"CO-010", "WL-0058"} for ev in s["evidence"])
