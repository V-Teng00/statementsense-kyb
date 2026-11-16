"""SQLite persistence for runs, reviews and the audit log. Every write is masked."""
import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .masking import mask

log = logging.getLogger("statementsense.audit")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, created_at TEXT, response_json TEXT, recommended_verdict TEXT,
  review_status TEXT, final_verdict TEXT, metrics_json TEXT);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, created_at TEXT, reviewer TEXT,
  decision TEXT, recommended_verdict TEXT, final_verdict TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, event TEXT, payload_json TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def audit(self, run_id: str, event: str, payload: dict) -> None:
        payload = mask(payload)
        line = json.dumps({"run_id": run_id, "event": event, **payload}, default=str)
        log.info(line)
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO audit(run_id, ts, event, payload_json) VALUES (?,?,?,?)",
                      (run_id, now(), event, json.dumps(payload, default=str)))

    def save_run(self, run_id: str, response: dict, metrics: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?)",
                      (run_id, now(), json.dumps(mask(response)), response["screening"]["verdict"],
                       response["review_status"], None, json.dumps(mask(metrics), default=str)))

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not r:
                return None
            reviews = [dict(x) for x in c.execute(
                "SELECT reviewer, decision, recommended_verdict, final_verdict, reason, created_at "
                "FROM reviews WHERE run_id=? ORDER BY id", (run_id,))]
        resp = json.loads(r["response_json"])
        resp["review_status"] = r["review_status"]
        return {"response": resp, "final_verdict": r["final_verdict"], "reviews": reviews,
                "metrics": json.loads(r["metrics_json"] or "{}"), "created_at": r["created_at"]}

    def list_runs(self, limit: int = 50) -> List[dict]:
        with self._conn() as c:
            return [dict(x) for x in c.execute(
                "SELECT run_id, created_at, recommended_verdict, review_status, final_verdict "
                "FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))]

    def add_review(self, run_id: str, reviewer: str, decision: str, recommended: str,
                   final: str, reason: str) -> str:
        status = "ACCEPTED" if decision == "accept" else "OVERRIDDEN"
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO reviews(run_id, created_at, reviewer, decision, recommended_verdict, "
                      "final_verdict, reason) VALUES (?,?,?,?,?,?,?)",
                      (run_id, now(), reviewer, decision, recommended, final, mask(reason)))
            c.execute("UPDATE runs SET review_status=?, final_verdict=? WHERE run_id=?", (status, final, run_id))
        return status

    def audit_log(self, run_id: str) -> List[dict]:
        with self._conn() as c:
            return [{"ts": r["ts"], "event": r["event"], **json.loads(r["payload_json"])}
                    for r in c.execute("SELECT * FROM audit WHERE run_id=? ORDER BY id", (run_id,))]
