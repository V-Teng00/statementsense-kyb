"""PDF -> structured statement fields.

Deterministic first: text layer (pdfplumber) or OCR (tesseract) -> words with x/y
positions -> lines -> header regexes + transaction rows by column position.
Totals are summed here in code (Decimal). Transaction descriptions are never
passed to an LLM, so instructions hidden in them have no effect.
"""
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber

from .config import settings

AMOUNT_RE = re.compile(r"^-?(?:RM)?\d{1,3}(?:,\d{3})*\.\d{2}$|^-?\d+\.\d{2}$")
DATE_FULL_RE = re.compile(r"^(\d{1,2}) ([A-Z][a-z]{2}) (\d{4})")
DATE_SHORT_RE = re.compile(r"^(\d{1,2}) ([A-Z][a-z]{2})\b")
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

HOLDER_RE = re.compile(r"Account\s*holder\s*[:\-]\s*(.+)", re.I)
PERIOD_RE = re.compile(
    r"Statement\s*(?:date|period)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\s*(?:to|-|–|until)\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})",
    re.I)
MONEY = r"(?:RM\s*)?(-?[\d,]+\.\d{2})"
OPENING_RE = re.compile(r"Opening\s*balance\s*[:\-]?\s*" + MONEY, re.I)
CLOSING_RE = re.compile(r"Closing\s*balance\s*[:\-]?\s*" + MONEY, re.I)
TOT_CR_RE = re.compile(r"Total\s*credits?\s*[:\-]?\s*" + MONEY, re.I)
TOT_DR_RE = re.compile(r"Total\s*debits?\s*[:\-]?\s*" + MONEY, re.I)


class ExtractionError(Exception):
    pass


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float


@dataclass
class Txn:
    date: str
    amount: Decimal
    direction: str  # credit | debit
    balance: Optional[Decimal] = None


@dataclass
class Extracted:
    method: str
    lines: List[str]
    account_holder: Optional[str] = None
    period_start: Optional[str] = None
    period_end: Optional[str] = None
    opening: Optional[Decimal] = None
    closing: Optional[Decimal] = None
    printed_credits: Optional[Decimal] = None
    printed_debits: Optional[Decimal] = None
    txns: List[Txn] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ambiguous_rows: int = 0

    @property
    def header_text(self) -> str:
        """Text above the transaction table (what the LLM fallback may see)."""
        out = []
        for ln in self.lines:
            if re.match(r"^\s*Date\b", ln):
                break
            out.append(ln)
        return "\n".join(out[:40])

    @property
    def full_text(self) -> str:
        return "\n".join(self.lines)


def _dec(s: str) -> Decimal:
    return Decimal(s.replace("RM", "").replace(",", "").strip())


# ---------- word sources ----------
def _words_from_text_layer(pdf) -> List[List[Word]]:
    pages = []
    for page in pdf.pages:
        ws = page.extract_words(keep_blank_chars=False, use_text_flow=False) or []
        pages.append([Word(w["text"], w["x0"], w["x1"], w["top"]) for w in ws])
    return pages


def ocr_available() -> bool:
    return settings.OCR_ENABLED and shutil.which("tesseract") is not None


def _lines_from_ocr(path: Path) -> List[List[Word]]:
    """OCR each page; use tesseract's own line detection (robust to skewed scans)."""
    import pypdfium2 as pdfium
    import pytesseract

    lines: List[List[Word]] = []
    doc = pdfium.PdfDocument(str(path))
    try:
        for i in range(len(doc)):
            img = doc[i].render(scale=300 / 72).to_pil()
            d = pytesseract.image_to_data(img, config="--psm 6", output_type=pytesseract.Output.DICT)
            page_lines: Dict[tuple, List[Word]] = {}
            for j, t in enumerate(d["text"]):
                t = (t or "").strip()
                if t and float(d["conf"][j]) > 0:
                    key = (d["block_num"][j], d["par_num"][j], d["line_num"][j])
                    x0 = d["left"][j]
                    page_lines.setdefault(key, []).append(Word(t, x0, x0 + d["width"][j], d["top"][j]))
            lines.extend(sorted(l, key=lambda w: w.x0) for l in page_lines.values())
    finally:
        doc.close()
    return lines


def _group_lines(words: List[Word], tol: float) -> List[List[Word]]:
    words = sorted(words, key=lambda w: (w.top, w.x0))
    lines: List[List[Word]] = []
    for w in words:
        if lines and abs(lines[-1][0].top - w.top) <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(l, key=lambda w: w.x0) for l in lines]


# ---------- parsing ----------
def _find_columns(line: List[Word]) -> Optional[Dict[str, Tuple[float, float]]]:
    """Header row -> {'debit': (x0, x1), 'credit': ..., 'balance': ...}. Spans include '(RM)'."""
    cols: Dict[str, Tuple[float, float]] = {}
    for i, w in enumerate(line):
        key = w.text.lower().strip(":")
        if key in ("debit", "debits", "withdrawal", "withdrawals", "credit", "credits",
                   "deposit", "deposits", "balance"):
            name = {"withdrawal": "debit", "withdrawals": "debit", "debits": "debit",
                    "deposit": "credit", "deposits": "credit", "credits": "credit"}.get(key, key)
            x1 = w.x1
            if i + 1 < len(line) and line[i + 1].text.upper().strip("()") == "RM":
                x1 = line[i + 1].x1
            cols[name] = (w.x0, x1)
    return cols if {"debit", "credit"} <= cols.keys() else None


def _assign_column(w: Word, cols: Dict[str, Tuple[float, float]], strict: bool) -> Tuple[str, bool]:
    """Return (column, ambiguous).

    Text layer: amounts are right-aligned under their header -> nearest right edge.
    OCR (strict): use centres and flag the row as ambiguous when it is not clearly
    closer to one column (scans drift, so a near-tie must not be guessed)."""
    cx = (w.x0 + w.x1) / 2
    if not strict:
        def dist(span):
            return min(abs(w.x1 - span[1]), abs(cx - (span[0] + span[1]) / 2))
        return min(cols, key=lambda k: dist(cols[k])), False
    d = sorted((abs(cx - (s[0] + s[1]) / 2), k) for k, s in cols.items())
    centres = sorted((s[0] + s[1]) / 2 for s in cols.values())
    spacing = min(b - a for a, b in zip(centres, centres[1:])) if len(centres) > 1 else 1.0
    ambiguous = len(d) > 1 and (d[1][0] - d[0][0]) < 0.35 * spacing
    return d[0][1], ambiguous


def _parse(all_lines: List[List[Word]], method: str) -> Extracted:
    text_lines = [" ".join(w.text for w in l) for l in all_lines]
    ex = Extracted(method=method, lines=text_lines)
    joined = "\n".join(text_lines)

    for ln in text_lines:
        m = HOLDER_RE.search(ln)
        if m and not ex.account_holder:
            ex.account_holder = re.sub(r"\s+", " ", m.group(1)).strip(" :") or None
    if (m := PERIOD_RE.search(joined)):
        ex.period_start, ex.period_end = (re.sub(r"\s+", " ", g).title() for g in m.groups())
    if (m := OPENING_RE.search(joined)):
        ex.opening = _dec(m.group(1))
    if (m := CLOSING_RE.search(joined)):
        ex.closing = _dec(m.group(1))
    if (m := TOT_CR_RE.search(joined)):
        ex.printed_credits = _dec(m.group(1))
    if (m := TOT_DR_RE.search(joined)):
        ex.printed_debits = _dec(m.group(1))

    year = ex.period_start[-4:] if ex.period_start else None
    cols = None
    for line, text in zip(all_lines, text_lines):
        if cols is None or _find_columns(line):
            c = _find_columns(line)
            if c:
                cols = c
                continue
        if cols is None:
            continue
        m = DATE_FULL_RE.match(text) or DATE_SHORT_RE.match(text)
        if not m or m.group(2) not in MONTHS:
            continue  # continuation lines (wrapped descriptions) are ignored by design
        date = f"{int(m.group(1)):02d} {m.group(2)} {m.group(3) if m.lastindex == 3 else (year or '')}".strip()
        amounts = [w for w in line if AMOUNT_RE.match(w.text.replace("RM", ""))]
        if not amounts:
            continue
        txn_amount, direction, balance = None, None, None
        for w in amounts:
            col, amb = _assign_column(w, cols, strict=(method == "ocr"))
            ex.ambiguous_rows += int(amb)
            val = _dec(w.text)
            if col == "balance":
                balance = val
            elif txn_amount is None:
                txn_amount, direction = val, col
        if txn_amount is None:
            continue
        ex.txns.append(Txn(date, abs(txn_amount), direction, balance))

    _cross_check_with_balances(ex)
    return ex


def _cross_check_with_balances(ex: Extracted) -> None:
    """Running-balance delta decides direction when it disagrees with column position."""
    prev = ex.opening
    fixed = 0
    for t in ex.txns:
        if prev is not None and t.balance is not None:
            delta = t.balance - prev
            if abs(abs(delta) - t.amount) <= Decimal("0.01"):
                want = "credit" if delta > 0 else "debit"
                if want != t.direction:
                    t.direction = want
                    fixed += 1
        prev = t.balance if t.balance is not None else None
    if fixed:
        ex.warnings.append(f"{fixed} row(s) re-classified by running-balance check")


def read_pdf(path: Path) -> Extracted:
    """Raises ExtractionError with a human-readable reason."""
    head = path.read_bytes()[:1024]
    if b"%PDF" not in head:
        raise ExtractionError("Not a PDF file")
    try:
        with pdfplumber.open(str(path)) as pdf:
            if not pdf.pages:
                raise ExtractionError("PDF has no pages")
            pages = _words_from_text_layer(pdf)
    except ExtractionError:
        raise
    except Exception as e:  # pdfminer raises many types on corrupt files
        raise ExtractionError(f"Corrupt or unreadable PDF ({type(e).__name__})")

    n_words = sum(len(p) for p in pages)
    if n_words >= 10:
        lines: List[List[Word]] = []
        for ws in pages:
            lines.extend(_group_lines(ws, tol=3))
        return _parse(lines, "text")

    # image-only PDF
    if not ocr_available():
        raise ExtractionError("Image-only (scanned) PDF and OCR is not available")
    try:
        ocr_lines = _lines_from_ocr(path)
    except Exception as e:
        raise ExtractionError(f"OCR failed ({type(e).__name__})")
    ex = _parse(ocr_lines, "ocr")
    ex.warnings.append("Extracted by OCR from a scanned image; verify figures")
    return ex


# ---------- totals ----------
def compute_totals(ex: Extracted) -> Tuple[Optional[Decimal], Optional[Decimal], List[str]]:
    """Return (credits, debits, warnings). Arithmetic in code only."""
    warnings: List[str] = []
    cr = sum((t.amount for t in ex.txns if t.direction == "credit"), Decimal("0"))
    dr = sum((t.amount for t in ex.txns if t.direction == "debit"), Decimal("0"))
    have_rows = bool(ex.txns)

    reconciles = None
    if have_rows and ex.opening is not None and ex.closing is not None:
        reconciles = abs(ex.opening + cr - dr - ex.closing) <= Decimal("0.01")

    printed = ex.printed_credits is not None and ex.printed_debits is not None
    if printed and have_rows:
        if abs(cr - ex.printed_credits) <= Decimal("0.01") and abs(dr - ex.printed_debits) <= Decimal("0.01"):
            return ex.printed_credits, ex.printed_debits, warnings
        if reconciles:
            warnings.append("Printed totals disagree with transactions; using computed totals (they reconcile with balances)")
            return cr, dr, warnings
        warnings.append("Printed totals disagree with transactions and balances do not reconcile; using printed totals")
        return ex.printed_credits, ex.printed_debits, warnings
    if printed:
        warnings.append("No transaction rows parsed; using printed totals")
        return ex.printed_credits, ex.printed_debits, warnings
    if have_rows:
        warnings.append("Totals not printed; computed from transactions")
        if reconciles is False:
            warnings.append("Computed totals do not reconcile with opening/closing balance")
        elif reconciles is None:
            warnings.append("No opening/closing balance to reconcile against")
        return cr, dr, warnings
    return None, None, warnings


def format_period(start: str, end: str) -> Optional[str]:
    try:
        s = datetime.strptime(start, "%d %b %Y")
        e = datetime.strptime(end, "%d %b %Y")
    except ValueError:
        return None
    if e < s:
        return None
    return f"{s:%d %b %Y} - {e:%d %b %Y}"


def finalize(ex: Extracted) -> Tuple[Optional[dict], Optional[str], List[str]]:
    """Validate an Extracted into the 4 required fields.
    Returns (data, error, warnings). data is None when anything required is missing."""
    warnings = list(ex.warnings)
    missing = []
    period = format_period(ex.period_start, ex.period_end) if ex.period_start and ex.period_end else None
    if not period:
        missing.append("statement_period")
    if not ex.account_holder:
        missing.append("account_holder")

    if ex.method == "ocr" and ex.ambiguous_rows:
        reconciles = False
        if ex.opening is not None and ex.closing is not None and ex.txns:
            cr = sum((t.amount for t in ex.txns if t.direction == "credit"), Decimal("0"))
            dr = sum((t.amount for t in ex.txns if t.direction == "debit"), Decimal("0"))
            reconciles = abs(ex.opening + cr - dr - ex.closing) <= Decimal("0.01")
        if not reconciles:
            return None, (f"Scanned PDF: {ex.ambiguous_rows} amount(s) could not be reliably assigned to "
                          f"debit or credit, and there is no balance column to verify. Needs manual review."), warnings

    credits, debits, tw = compute_totals(ex)
    warnings += tw
    if credits is None or debits is None:
        missing += ["total_credits", "total_debits"]
    if missing:
        return None, "Could not extract required fields: " + ", ".join(missing), warnings
    return {
        "statement_period": period,
        "total_credits": float(credits.quantize(Decimal("0.01"))),
        "total_debits": float(debits.quantize(Decimal("0.01"))),
        "account_holder": ex.account_holder,
    }, None, warnings
