from datetime import date
from pathlib import Path

import pytest

from app.data_store import DataStore
from app.masking import mask, mask_text
from app.matching import compare_ids, compare_regs, name_score, normalize_company, reg_parts
from app.rules import (HardHit, Subject, build_subjects, decide_verdict, exact_identifier_hits,
                       officer_active, refutation)

DATA = Path(__file__).resolve().parent.parent / "data"
TODAY = date(2026, 11, 16)


@pytest.fixture(scope="module")
def store():
    return DataStore(DATA)


# ---------- identifiers ----------
def test_id_compare_ignores_formatting():
    assert compare_ids("710415-08-5531", "710415085531") == "match"
    assert compare_ids("710415-08-5531", "650203-01-5419") == "mismatch"
    assert compare_ids("710415-08-5531", None) == "unknown"


def test_registration_new_or_old_format():
    assert reg_parts("201801023456 (1287345-K)") == {"201801023456", "1287345K"}
    assert compare_regs("201801023456 (1287345-K)", "1287345-K") == "match"
    assert compare_regs("201801023456", "201801023456 (1287345-K)") == "match"
    assert compare_regs("201801023456 (1287345-K)", "202101216587 (1102096-D)") == "mismatch"


# ---------- names ----------
@pytest.mark.parametrize("a,b", [
    ("SINAR MAJU TRDG. SDN. BHD.", "Sinar Maju Trading Sdn Bhd"),
    ("LIM BROS BAKERY SDN BHD", "Lim Brothers Bakery Sdn Bhd"),
    ("PANTAS LOGISTIK SDN. BHD.", "Pantas Logistik Sdn Bhd"),
])
def test_company_abbreviations_normalise(a, b):
    assert normalize_company(a) == normalize_company(b)


def test_person_name_variants_score_high():
    assert name_score("Wei Ming Tan", "Tan Wei Ming", "individual") == 100
    assert name_score("Raju Muthusamy", "Raju a/l Muthusamy", "individual") == 100
    assert name_score("Rosli bin Hamzah", "Rosli Hamzah", "individual") == 100
    assert name_score("Lee Kah Wai", "Teh Kok Wai", "individual") < 70


# ---------- officers ----------
def test_officer_active_dates():
    assert officer_active({"appointed_on": "2019-01-01", "resigned_on": None}, TODAY)
    assert not officer_active({"appointed_on": "2019-01-01", "resigned_on": "2024-05-01"}, TODAY)
    assert officer_active({"appointed_on": "2019-01-01", "resigned_on": "2027-01-01"}, TODAY)
    assert not officer_active({"appointed_on": "2027-01-01", "resigned_on": None}, TODAY)


def test_resigned_director_not_screened(store):
    company = {"company_id": "CO-X", "name": "X Sdn Bhd", "registration_no": None,
               "officers": [{"person_id": "P003", "role": "Director", "appointed_on": "2019-03-27",
                             "resigned_on": "2024-01-01"}], "shareholders": []}
    subs = {s.subject_id: s for s in build_subjects(company, store, TODAY)}
    assert subs["P003"].screened is False
    assert exact_identifier_hits(list(subs.values()), store.watchlist) == []  # P003 is on WL by ID


def test_shareholder_is_screened(store):
    subs = build_subjects(store.company("CO-009"), store, TODAY)
    hits = exact_identifier_hits(subs, store.watchlist)
    assert ("P017", "WL-0042", "id_number") in [(h.subject_id, h.entry_id, h.basis) for h in hits]


# ---------- hard hits ----------
@pytest.mark.parametrize("cid,expected", [
    ("CO-002", {("P003", "WL-0007")}),
    ("CO-003", {("CO-003", "WL-0015")}),
    ("CO-008", {("P013", "WL-0066")}),
    ("CO-001", set()),
    ("CO-004", set()),   # same name as WL-0023 but different ID: not a hard hit
])
def test_exact_identifier_hits(store, cid, expected):
    subs = build_subjects(store.company(cid), store, TODAY)
    assert {(h.subject_id, h.entry_id) for h in exact_identifier_hits(subs, store.watchlist)} == expected


def test_refutation_on_conflicting_id(store):
    p = store.person("P006")
    s = Subject("P006", "individual", p["full_name"], ["Director"], p["id_number"], p["date_of_birth"])
    assert refutation(s, store.watch_entry("WL-0023")) == "ID number differs"
    p8 = store.person("P008")
    s8 = Subject("P008", "individual", p8["full_name"], ["Director"], p8["id_number"], p8["date_of_birth"])
    assert refutation(s8, store.watch_entry("WL-0031")) is None  # no ID on entry, DOB equal


# ---------- verdict mapping ----------
def _subs(store, cid):
    return build_subjects(store.company(cid), store, TODAY)


def test_verdict_hit_beats_everything(store):
    d = decide_verdict("CO-002", _subs(store, "CO-002"), [HardHit("P003", "WL-0007", "id_number")], [],
                       ["some flag"], store)
    assert d.verdict == "HIT"
    assert all(src in {"P003", "WL-0007"} for ev in d.evidence for src in ev["sources"])


def test_verdict_review_from_unrefuted_possible_match(store):
    f = [{"subject_id": "P008", "entry_id": "WL-0031", "assessment": "possible_match", "reasoning": "order swap"}]
    assert decide_verdict("CO-005", _subs(store, "CO-005"), [], f, [], store).verdict == "REVIEW"


def test_verdict_refuted_possible_match_is_clear(store):
    f = [{"subject_id": "P006", "entry_id": "WL-0023", "assessment": "possible_match", "reasoning": "same name",
          "refuted_by": "ID number differs"}]
    d = decide_verdict("CO-004", _subs(store, "CO-004"), [], f, [], store)
    assert d.verdict == "CLEAR" and "WL-0023" in d.rationale


def test_verdict_flags_force_review(store):
    assert decide_verdict(None, [], [], [], ["Account holder could not be resolved"], store).verdict == "REVIEW"


def test_llm_cannot_produce_hit(store):
    f = [{"subject_id": "P008", "entry_id": "WL-0031", "assessment": "possible_match", "reasoning": "certain!"}]
    assert decide_verdict("CO-005", _subs(store, "CO-005"), [], f, [], store).verdict != "HIT"


# ---------- masking ----------
def test_masking():
    assert mask_text("IC 860411-10-5642 acct 5621-007919") == "IC **********5642 acct *******7919"
    assert mask({"a": ["201601034512"]}) == {"a": ["********4512"]}
