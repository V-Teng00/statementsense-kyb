"""FastAPI app.

POST /runs                 upload a .zip of statement PDFs -> extraction + screening recommendation
GET  /runs/{run_id}        stored result + review history
GET  /runs/{run_id}/audit  audit log (tool calls, model, tokens, cost, latency, verdict, review)
POST /reviews/{run_id}     human decision: accept or override, reason mandatory
POST /data/{dataset}       upsert companies / people / watchlist records (no code change needed)
GET  /review               minimal review screen
"""
import logging
from typing import List

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from .config import settings
from .data_store import DATASETS, DataStore
from .graph import BadUpload, run_pipeline
from .models import ReviewRequest, RunResponse
from .store import RunStore

logging.basicConfig(level=logging.INFO, format="%(message)s")

app = FastAPI(title="StatementSense + KYB Screening", version="1.0")
data_store = DataStore(settings.DATA_DIR)
run_store = RunStore(settings.DB_PATH)


@app.get("/health")
def health():
    data_store.refresh()
    return {"status": "ok", "provider": settings.LLM_PROVIDER, "model": settings.model_name(),
            "records": {k: len(getattr(data_store, k)) for k in DATASETS}}


@app.post("/runs", response_model=RunResponse, response_model_exclude_none=True)
async def create_run(file: UploadFile = File(..., description=".zip of bank statement PDFs")):
    raw = await file.read()
    try:
        result = run_pipeline(raw, data_store, run_store)
    except BadUpload as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result["response"]


@app.get("/runs")
def list_runs():
    return run_store.list_runs()


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    r = run_store.get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return r


@app.get("/runs/{run_id}/audit")
def get_audit(run_id: str):
    if not run_store.get_run(run_id):
        raise HTTPException(404, "run not found")
    return run_store.audit_log(run_id)


@app.post("/reviews/{run_id}")
def review(run_id: str, body: ReviewRequest):
    r = run_store.get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    recommended = r["response"]["screening"]["verdict"]
    final = recommended if body.decision == "accept" else body.final_verdict
    if body.decision == "accept" and recommended == "REVIEW":
        raise HTTPException(422, "A REVIEW recommendation must be resolved: use decision='override' "
                                 "with final_verdict CLEAR or HIT")
    if body.decision == "override" and final == recommended:
        raise HTTPException(422, "override must change the verdict; use decision='accept' instead")
    status = run_store.add_review(run_id, body.reviewer, body.decision, recommended, final, body.reason)
    run_store.audit(run_id, "review", {"reviewer": body.reviewer, "decision": body.decision,
                                       "recommended_verdict": recommended, "final_verdict": final,
                                       "reason": body.reason})
    return {"run_id": run_id, "review_status": status, "recommended_verdict": recommended,
            "final_verdict": final, "reviewer": body.reviewer, "reason": body.reason}


@app.post("/data/{dataset}")
def upsert_data(dataset: str, records: List[dict] = Body(...)):
    if dataset not in DATASETS:
        raise HTTPException(404, f"dataset must be one of {list(DATASETS)}")
    key = DATASETS[dataset][1]
    bad = [i for i, r in enumerate(records) if key not in r]
    if bad:
        raise HTTPException(422, f"records {bad} are missing '{key}'")
    result = data_store.upsert(dataset, records)
    run_store.audit("-", "data_upsert", result)
    return result


@app.get("/review", response_class=HTMLResponse)
def review_screen():
    return _REVIEW_HTML


_REVIEW_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>KYB review</title>
<style>body{font:14px system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 12px;color:#222}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px;text-align:left}
.v{font-weight:600}.HIT{color:#b00020}.REVIEW{color:#a15c00}.CLEAR{color:#1b7f3b}
pre{background:#f6f6f6;padding:10px;overflow:auto;max-height:320px}button{padding:6px 12px}
textarea,input,select{width:100%;box-sizing:border-box;margin:4px 0 10px;padding:6px}</style></head><body>
<h2>KYB review queue</h2><table id="t"><tr><th>Run</th><th>Created</th><th>Recommended</th><th>Status</th><th>Final</th></tr></table>
<div id="d"></div>
<script>
async function load(){const rs=await (await fetch('/runs')).json();const t=document.getElementById('t');
rs.forEach(r=>{const tr=t.insertRow();tr.innerHTML=`<td><a href="#" onclick="show('${r.run_id}')">${r.run_id}</a></td><td>${r.created_at.slice(0,19)}</td><td class="v ${r.recommended_verdict}">${r.recommended_verdict}</td><td>${r.review_status}</td><td>${r.final_verdict||''}</td>`});}
async function show(id){const r=await (await fetch('/runs/'+id)).json();const s=r.response.screening;
document.getElementById('d').innerHTML=`<h3>${id} <span class="v ${s.verdict}">${s.verdict}</span></h3><p>${s.rationale}</p>
<pre>${JSON.stringify(r.response,null,2)}</pre><h4>Decision</h4>
<select id="dec"><option value="accept">Accept recommendation</option><option value="override">Override</option></select>
<select id="fv"><option></option><option>CLEAR</option><option>REVIEW</option><option>HIT</option></select>
<input id="who" placeholder="Reviewer"><textarea id="why" placeholder="Reason (required)"></textarea>
<button onclick="send('${id}')">Submit</button> <span id="m"></span><h4>History</h4><pre>${JSON.stringify(r.reviews,null,2)}</pre>`;}
async function send(id){const b={decision:dec.value,reason:why.value,reviewer:who.value};if(fv.value)b.final_verdict=fv.value;
const r=await fetch('/reviews/'+id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
document.getElementById('m').textContent=r.ok?'Saved':'Error: '+(await r.text());if(r.ok)setTimeout(()=>location.reload(),600);}
load();</script></body></html>"""
