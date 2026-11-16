"""Tools exposed to the screening agent.

Identifier comparisons are computed here in code and returned as match/mismatch/unknown,
so the model never needs (or sees) raw ID numbers. All results are masked."""
import json
from typing import List, Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .masking import mask
from .matching import name_score
from .models import SubmitFindings
from .rules import identifier_comparison, officer_active

# Retrieval recall vs noise: 70 keeps word-order swaps, bin/a/l variants and abbreviations
# (all score ~100 after normalisation) while dropping unrelated names that share one token.
NAME_THRESHOLD = 70


class LookupCompanyArgs(BaseModel):
    query: str = Field(..., description="company_id (e.g. CO-001) or company name")


class LookupPersonArgs(BaseModel):
    person_id: str = Field(..., description="person_id, e.g. P001")


class SearchWatchlistArgs(BaseModel):
    name: str = Field(..., description="Name to search (person or company)")
    entry_type: Literal["individual", "entity"]
    subject_id: Optional[str] = Field(None, description="The subject being screened (CO-... or P...). "
                                                         "Always pass it so identifiers can be compared.")


def build_tools(ctx) -> List[StructuredTool]:
    store = ctx.data

    def _log(name, args, result):
        ctx.record_tool(name, args, result)
        return json.dumps(mask(result), ensure_ascii=False)

    def _company_view(c: dict) -> dict:
        officers = []
        for o in c.get("officers", []):
            p = store.person(o["person_id"]) or {}
            officers.append({"person_id": o["person_id"], "name": p.get("full_name"), "role": o.get("role"),
                             "appointed_on": o.get("appointed_on"), "resigned_on": o.get("resigned_on"),
                             "active": officer_active(o, ctx.as_of)})
        holders = []
        for s in c.get("shareholders", []):
            if s.get("holder_type") == "company":
                nm = (store.company(s["holder_id"]) or {}).get("name")
            else:
                nm = (store.person(s["holder_id"]) or {}).get("full_name")
            holders.append({"holder_type": s.get("holder_type"), "holder_id": s["holder_id"], "name": nm,
                            "percent": s.get("percent")})
        return {"company_id": c["company_id"], "name": c["name"], "registration_no": c.get("registration_no"),
                "address": c.get("address"), "industry": c.get("industry"),
                "officers": officers, "shareholders": holders}

    def lookup_company(query: str) -> str:
        """Look up a company by company_id or name. Returns officers (with active flag) and shareholders."""
        q = query.strip()
        c = store.company(q.upper())
        if c:
            res = {"found": True, "company": _company_view(c)}
        else:
            cands = [x for x in store.company_candidates(q, k=3) if x["score"] >= 60]
            res = {"found": bool(cands), "candidates": [{"company_id": x["company_id"], "name": x["name"],
                                                          "name_score": x["score"]} for x in cands]}
        return _log("lookup_company", {"query": query}, res)

    def lookup_person(person_id: str) -> str:
        """Look up a person by person_id: name, date of birth, masked ID number, roles."""
        p = store.person(person_id.strip().upper())
        if not p:
            return _log("lookup_person", {"person_id": person_id}, {"found": False})
        roles = []
        for c in store.companies:
            for o in c.get("officers", []):
                if o["person_id"] == p["person_id"]:
                    roles.append(f"{o.get('role')} of {c['company_id']}" + ("" if officer_active(o, ctx.as_of) else " (resigned)"))
            for s in c.get("shareholders", []):
                if s["holder_id"] == p["person_id"]:
                    roles.append(f"Shareholder {s.get('percent')}% of {c['company_id']}")
        return _log("lookup_person", {"person_id": person_id},
                    {"found": True, "person_id": p["person_id"], "full_name": p["full_name"],
                     "date_of_birth": p.get("date_of_birth"), "id_number": p.get("id_number"),
                     "nationality": p.get("nationality"), "roles": roles})

    def search_watchlist(name: str, entry_type: str, subject_id: Optional[str] = None) -> str:
        """Fuzzy search the watchlist (names and aliases). For each candidate returns a name score
        and code-computed identifier comparisons against the subject: match | mismatch | unknown."""
        subject = ctx.subjects.get((subject_id or "").strip().upper())
        if subject:
            ctx.screened.add(subject.subject_id)
        out = []
        for e in store.watchlist:
            if e.get("entry_type") != entry_type:
                continue
            score = max(name_score(name, n, entry_type) for n in [e["name"], *e.get("aliases", [])])
            cmp = identifier_comparison(subject, e) if subject else {}
            strong_id = "match" in (cmp.get("id_number"), cmp.get("registration_no"))
            if score >= NAME_THRESHOLD or strong_id or (score >= 50 and cmp.get("date_of_birth") == "match"):
                out.append({"entry_id": e["entry_id"], "name": e["name"], "aliases": e.get("aliases", []),
                            "list": e.get("list"), "reason": e.get("reason"), "listed_on": e.get("listed_on"),
                            "name_score": round(score, 1), "identifiers": cmp})
        out.sort(key=lambda x: -x["name_score"])
        if subject:  # remembered so code can catch candidates the agent never assessed
            for c in out[:8]:
                ctx.candidates[(subject.subject_id, c["entry_id"])] = c["name_score"]
        res = {"subject_id": subject.subject_id if subject else None,
               "subject_known": bool(subject), "candidates": out[:8]}
        return _log("search_watchlist", {"name": name, "entry_type": entry_type, "subject_id": subject_id}, res)

    def submit_findings(**kwargs) -> str:
        """Submit your final findings. Call exactly once, after screening every subject."""
        data = SubmitFindings(**kwargs)
        ctx.submitted = data
        return _log("submit_findings", {"n_findings": len(data.findings)}, {"received": True})

    return [
        StructuredTool.from_function(lookup_company, name="lookup_company", args_schema=LookupCompanyArgs),
        StructuredTool.from_function(lookup_person, name="lookup_person", args_schema=LookupPersonArgs),
        StructuredTool.from_function(search_watchlist, name="search_watchlist", args_schema=SearchWatchlistArgs),
        StructuredTool.from_function(submit_findings, name="submit_findings", args_schema=SubmitFindings,
                                     description="Submit your final findings. Call exactly once, after screening every subject."),
    ]