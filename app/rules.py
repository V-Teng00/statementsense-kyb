"""Deterministic screening rules. Everything here is certain; no LLM."""
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

from .matching import compare_dob, compare_ids, compare_regs, name_score


@dataclass
class Subject:
    subject_id: str            # CO-xxx or Pxxx
    kind: str                  # entity | individual
    name: str
    roles: List[str]
    id_number: Optional[str] = None
    date_of_birth: Optional[str] = None
    registration_no: Optional[str] = None
    screened: bool = True      # False = listed for context only (e.g. resigned officer)


@dataclass
class HardHit:
    subject_id: str
    entry_id: str
    basis: str                 # id_number | registration_no


@dataclass
class Decision:
    verdict: str
    rationale: str
    evidence: List[dict] = field(default_factory=list)


def _d(s: Optional[str]) -> Optional[date]:
    return date.fromisoformat(s) if s else None


def officer_active(officer: dict, as_of: date) -> bool:
    appointed, resigned = _d(officer.get("appointed_on")), _d(officer.get("resigned_on"))
    if appointed and appointed > as_of:
        return False
    return resigned is None or resigned > as_of


def build_subjects(company: dict, store, as_of: date, screen_resigned: bool = False) -> List[Subject]:
    """Company + officers + shareholders. One Subject per party (roles merged)."""
    subs: Dict[str, Subject] = {
        company["company_id"]: Subject(company["company_id"], "entity", company["name"], ["Account holder"],
                                       registration_no=company.get("registration_no"))
    }

    def add_person(pid: str, role: str, screened: bool):
        p = store.person(pid)
        if pid in subs:
            subs[pid].roles.append(role)
            subs[pid].screened = subs[pid].screened or screened
            return
        subs[pid] = Subject(pid, "individual", p["full_name"] if p else f"<unknown {pid}>", [role],
                            id_number=(p or {}).get("id_number"),
                            date_of_birth=(p or {}).get("date_of_birth"), screened=screened)

    for o in company.get("officers", []):
        active = officer_active(o, as_of)
        role = o.get("role", "Officer") + ("" if active else f" (resigned {o.get('resigned_on')})")
        add_person(o["person_id"], role, active or screen_resigned)

    for sh in company.get("shareholders", []):
        role = f"Shareholder {sh.get('percent', '?')}%"
        hid = sh["holder_id"]
        if sh.get("holder_type") == "company":
            c = store.company(hid)
            if hid in subs:
                subs[hid].roles.append(role)
            else:
                subs[hid] = Subject(hid, "entity", c["name"] if c else f"<unknown {hid}>", [role],
                                    registration_no=(c or {}).get("registration_no"))
        else:
            add_person(hid, role, True)
    return list(subs.values())


def exact_identifier_hits(subjects: List[Subject], watchlist: List[dict]) -> List[HardHit]:
    """HIT rule: exact person ID number or company registration number on the watchlist."""
    hits = []
    for s in subjects:
        if not s.screened:
            continue
        for e in watchlist:
            if s.kind == "individual" and s.id_number and compare_ids(s.id_number, e.get("id_number")) == "match":
                hits.append(HardHit(s.subject_id, e["entry_id"], "id_number"))
            elif s.kind == "entity" and s.registration_no and \
                    compare_regs(s.registration_no, e.get("registration_no")) == "match":
                hits.append(HardHit(s.subject_id, e["entry_id"], "registration_no"))
    return hits


def identifier_comparison(subject: Subject, entry: dict) -> Dict[str, str]:
    return {
        "id_number": compare_ids(subject.id_number, entry.get("id_number")),
        "date_of_birth": compare_dob(subject.date_of_birth, entry.get("date_of_birth")),
        "registration_no": compare_regs(subject.registration_no, entry.get("registration_no")),
    }


def refutation(subject: Subject, entry: dict) -> Optional[str]:
    """A conflicting identifier proves different parties, whatever the name similarity."""
    cmp = identifier_comparison(subject, entry)
    if cmp["id_number"] == "mismatch":
        return "ID number differs"
    if cmp["registration_no"] == "mismatch":
        return "registration number differs"
    if cmp["date_of_birth"] == "mismatch":
        return "date of birth differs"
    return None


def decide_verdict(company_id: Optional[str], subjects: List[Subject], hard_hits: List[HardHit],
                   findings: List[dict], flags: List[str], store) -> Decision:
    """Final mapping. findings = agent findings already validated (ids exist)."""
    by_id = {s.subject_id: s for s in subjects}
    evidence: List[dict] = []

    if hard_hits:
        parts = []
        for h in hard_hits:
            s, e = by_id[h.subject_id], store.watch_entry(h.entry_id)
            what = "ID number" if h.basis == "id_number" else "registration number"
            claim = f"{'/'.join(s.roles)} {s.name} matches watchlist entry {e['name']} ({e['list']}) on exact {what}"
            evidence.append({"claim": claim, "sources": [h.subject_id, h.entry_id]})
            parts.append(f"{s.roles[0]} {s.name} has an exact {what} match on the {e['list']} ({e['reason'].rstrip('.')})")
        hit_pairs = {(h.subject_id, h.entry_id) for h in hard_hits}
        others = [f for f in findings if (f["subject_id"], f["entry_id"]) not in hit_pairs]
        return Decision("HIT", "; ".join(parts) + ".", evidence + _review_evidence(others, by_id, store))

    review_ev = _review_evidence(findings, by_id, store)
    if review_ev:
        rationale = "; ".join(ev["claim"] for ev in review_ev) + ". No exact identifier confirms it, so a human must decide."
        return Decision("REVIEW", rationale, review_ev + _flag_evidence(flags, company_id))

    if flags:
        return Decision("REVIEW", "Screening could not be completed with certainty: " + "; ".join(flags) + ".",
                        _flag_evidence(flags, company_id))

    screened = [s for s in subjects if s.screened]
    names = ", ".join(f"{s.name} ({s.subject_id})" for s in screened)
    refuted = [f for f in findings if f.get("refuted_by") and _best_name_score(by_id[f["subject_id"]], store.watch_entry(f["entry_id"])) >= 85]
    rationale = f"No watchlist match for the company or its active officers and shareholders: {names}."
    if refuted:
        rationale += " Name-similar entries were ruled out by conflicting identifiers: " + "; ".join(
            f"{f['entry_id']} vs {f['subject_id']} ({f['refuted_by']})" for f in refuted) + "."
    evidence = [{"claim": f"Screened {s.name}: no match", "sources": [s.subject_id]} for s in screened]
    evidence += [{"claim": f"{f['entry_id']} is not {f['subject_id']}: {f['refuted_by']}",
                  "sources": [f["subject_id"], f["entry_id"]]} for f in refuted]
    return Decision("CLEAR", rationale, evidence)


def _best_name_score(subject: Subject, entry: dict) -> float:
    return max(name_score(subject.name, n, subject.kind) for n in [entry["name"], *entry.get("aliases", [])])


def _review_evidence(findings: List[dict], by_id: Dict[str, Subject], store) -> List[dict]:
    out = []
    for f in findings:
        if f["assessment"] != "possible_match" or f.get("refuted_by"):
            continue
        s, e = by_id[f["subject_id"]], store.watch_entry(f["entry_id"])
        basis = []
        cmp = identifier_comparison(s, e)
        if cmp["date_of_birth"] == "match":
            basis.append("date of birth matches")
        if s.kind == "individual" and cmp["id_number"] == "unknown":
            basis.append("watchlist entry has no ID number")
        if s.kind == "entity" and cmp["registration_no"] == "unknown":
            basis.append("watchlist entry has no registration number")
        claim = (f"{'/'.join(s.roles)} {s.name} is a possible match for watchlist entry "
                 f"'{e['name']}' ({e['list']}): {f['reasoning'].rstrip('.')}"
                 + (f"; {', '.join(basis)}" if basis else ""))
        out.append({"claim": claim, "sources": [s.subject_id, e["entry_id"]]})
    return out


def _flag_evidence(flags: List[str], company_id: Optional[str]) -> List[dict]:
    return [{"claim": fl, "sources": [company_id] if company_id else []} for fl in flags]
