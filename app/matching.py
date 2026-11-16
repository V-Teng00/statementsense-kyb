"""Deterministic normalization and fuzzy scoring. No LLM here."""
import re
from typing import Optional, Set

from rapidfuzz import fuzz

# Company abbreviations seen in Malaysian statements -> canonical token
_COMPANY_ABBR = {
    "TRDG": "TRADING", "TRD": "TRADING", "BROS": "BROTHERS", "BRO": "BROTHERS",
    "ENT": "ENTERPRISE", "ENTPR": "ENTERPRISE", "ENGG": "ENGINEERING", "ENG": "ENGINEERING",
    "MFG": "MANUFACTURING", "SVCS": "SERVICES", "SVS": "SERVICES", "SVC": "SERVICES",
    "INTL": "INTERNATIONAL", "CORP": "CORPORATION", "MSIA": "MALAYSIA", "M'SIA": "MALAYSIA",
    "IND": "INDUSTRIES", "HLDGS": "HOLDINGS", "HLDG": "HOLDINGS", "TECH": "TECHNOLOGY",
    "&": "AND",
}
# Legal-form tokens dropped for comparison
_COMPANY_SUFFIX = {"SDN", "BHD", "BERHAD", "SENDIRIAN", "PLT", "LTD", "LIMITED", "PTE", "INC"}

# Malay/Indian patronymic connectors and honorifics dropped for person comparison.
# NB: "TAN" is a surname, so "TAN SRI" is NOT stripped.
_PERSON_STOP = {"BIN", "BINTI", "BTE", "BT", "BINTE", "AL", "AP", "SO", "DO",
                "DATO", "DATUK", "DATIN", "DR", "MR", "MRS", "MS", "MADAM", "HAJI", "HAJAH",
                "ENCIK", "PUAN", "CIK"}


def _clean(s: str) -> str:
    s = (s or "").upper()
    s = s.replace("A/L", " AL ").replace("A/P", " AP ").replace("S/O", " SO ").replace("D/O", " DO ")
    s = re.sub(r"[^A-Z0-9&' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_company(name: str) -> str:
    toks = [_COMPANY_ABBR.get(t, t) for t in _clean(name).split()]
    toks = [t for t in toks if t not in _COMPANY_SUFFIX]
    return " ".join(toks)


def normalize_person(name: str) -> str:
    toks = [t for t in _clean(name).split() if t not in _PERSON_STOP]
    return " ".join(toks)


def person_tokens(name: str) -> Set[str]:
    return set(normalize_person(name).split())


def name_score(a: str, b: str, kind: str) -> float:
    """0-100 similarity after normalization. Order-insensitive (token_set / token_sort)."""
    if kind == "entity":
        na, nb = normalize_company(a), normalize_company(b)
    else:
        na, nb = normalize_person(a), normalize_person(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 100.0
    return float(max(fuzz.token_sort_ratio(na, nb), 0.9 * fuzz.token_set_ratio(na, nb)))


# ---------- identifiers ----------
def norm_id_number(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    d = re.sub(r"\D", "", v)
    return d or None


def reg_parts(v: Optional[str]) -> Set[str]:
    """Malaysian company reg no: new 12-digit (201601034512) and/or old (1199876-A)."""
    if not v:
        return set()
    s = v.upper()
    parts = set(re.findall(r"\b\d{12}\b", s))
    parts |= {re.sub(r"[^0-9A-Z]", "", m) for m in re.findall(r"\b\d{4,7}\s*-?\s*[A-Z]\b", s)}
    return parts


def compare_ids(a: Optional[str], b: Optional[str]) -> str:
    """match | mismatch | unknown (one side missing)."""
    na, nb = norm_id_number(a), norm_id_number(b)
    if not na or not nb:
        return "unknown"
    return "match" if na == nb else "mismatch"


def compare_regs(a: Optional[str], b: Optional[str]) -> str:
    pa, pb = reg_parts(a), reg_parts(b)
    if not pa or not pb:
        return "unknown"
    return "match" if pa & pb else "mismatch"


def compare_dob(a: Optional[str], b: Optional[str]) -> str:
    if not a or not b:
        return "unknown"
    return "match" if a.strip() == b.strip() else "mismatch"
