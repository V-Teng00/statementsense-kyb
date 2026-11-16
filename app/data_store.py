"""Reference data (companies, people, watchlist) loaded from DATA_DIR.

Files are re-read whenever their mtime changes, and POST /data/{dataset} upserts
records into them, so new data needs no code change or restart."""
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .matching import name_score, normalize_company

DATASETS = {
    "companies": ("companies.json", "company_id"),
    "people": ("people.json", "person_id"),
    "watchlist": ("watchlist.json", "entry_id"),
}


class DataStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self._lock = threading.RLock()
        self._mtimes: Dict[str, float] = {}
        self._data: Dict[str, List[dict]] = {k: [] for k in DATASETS}
        self.refresh()

    # ---------- loading ----------
    def refresh(self) -> None:
        with self._lock:
            for key, (fname, _) in DATASETS.items():
                path = self.data_dir / fname
                mtime = path.stat().st_mtime if path.exists() else -1.0
                if self._mtimes.get(key) != mtime:
                    self._data[key] = json.loads(path.read_text("utf-8")) if path.exists() else []
                    self._mtimes[key] = mtime

    def upsert(self, dataset: str, records: List[dict]) -> dict:
        if dataset not in DATASETS:
            raise KeyError(dataset)
        fname, key = DATASETS[dataset]
        with self._lock:
            self.refresh()
            by_id = {r[key]: r for r in self._data[dataset]}
            added = sum(1 for r in records if r[key] not in by_id)
            for r in records:
                by_id[r[key]] = r
            rows = list(by_id.values())
            self.data_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.data_dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.data_dir / fname)
            self._mtimes.pop(dataset, None)
            self.refresh()
            return {"dataset": dataset, "added": added, "updated": len(records) - added, "total": len(rows)}

    # ---------- accessors ----------
    @property
    def companies(self) -> List[dict]:
        return self._data["companies"]

    @property
    def people(self) -> List[dict]:
        return self._data["people"]

    @property
    def watchlist(self) -> List[dict]:
        return self._data["watchlist"]

    def company(self, company_id: str) -> Optional[dict]:
        return next((c for c in self.companies if c["company_id"] == company_id), None)

    def person(self, person_id: str) -> Optional[dict]:
        return next((p for p in self.people if p["person_id"] == person_id), None)

    def watch_entry(self, entry_id: str) -> Optional[dict]:
        return next((w for w in self.watchlist if w["entry_id"] == entry_id), None)

    def companies_by_normalized_name(self, name: str) -> List[dict]:
        n = normalize_company(name)
        return [c for c in self.companies if normalize_company(c["name"]) == n]

    def company_candidates(self, name: str, address: Optional[str] = None, k: int = 5) -> List[dict]:
        scored = []
        for c in self.companies:
            s = name_score(name, c["name"], "entity")
            if address and c.get("address"):
                s = 0.8 * s + 0.2 * name_score(address, c["address"], "entity")
            scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [{"score": round(s, 1), **c} for s, c in scored[:k]]
