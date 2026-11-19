"""Pydantic models for API I/O and LLM structured output."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

Verdict = Literal["CLEAR", "REVIEW", "HIT"]


# ---------- API response ----------
class StatementData(BaseModel):
    statement_period: str
    total_credits: float
    total_debits: float
    account_holder: str


class FileResult(BaseModel):
    file_name: str
    status: Literal["processed", "failed"]
    data: Optional[StatementData] = None
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    method: Optional[str] = None  # text | ocr | text+llm_fallback


class Summary(BaseModel):
    grand_total_credits: float
    grand_total_debits: float
    total_files_processed: int
    total_files_failed: int


class Evidence(BaseModel):
    claim: str
    sources: List[str]


class Screening(BaseModel):
    company_id: Optional[str]
    verdict: Verdict
    rationale: str
    evidence: List[Evidence] = Field(default_factory=list)


class RunResponse(BaseModel):
    run_id: str
    summary: Summary
    files: List[FileResult]
    screening: Screening
    review_status: Literal["PENDING", "ACCEPTED", "OVERRIDDEN"] = "PENDING"


# ---------- Review ----------
class ReviewRequest(BaseModel):
    decision: Literal["accept", "override"]
    final_verdict: Optional[Verdict] = None
    reason: str = Field(..., min_length=5, description="Mandatory reviewer reason")
    reviewer: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check(self):
        if self.decision == "override" and not self.final_verdict:
            raise ValueError("final_verdict is required when decision is 'override'")
        if self.decision == "accept" and self.final_verdict:
            raise ValueError("final_verdict must be empty when decision is 'accept' (the recommended verdict is kept)")
        return self


# ---------- LLM structured outputs ----------
class HeaderFields(BaseModel):
    """Fields the LLM may extract when regex fails. null if not present — never guess."""
    account_holder: Optional[str] = Field(None, description="Account holder name exactly as printed")
    period_start: Optional[str] = Field(None, description="Statement start date, format 'DD Mon YYYY'")
    period_end: Optional[str] = Field(None, description="Statement end date, format 'DD Mon YYYY'")


class CompanyChoice(BaseModel):
    company_id: Optional[str] = Field(None, description="One of the candidate company_ids, or null if none fits")
    reason: str


class Finding(BaseModel):
    subject_id: str = Field(..., description="Screened subject: company_id (CO-...) or person_id (P...)")
    entry_id: str = Field(..., description="Watchlist entry_id (WL-...)")
    assessment: Literal["possible_match", "not_match"]
    reasoning: str


class SubmitFindings(BaseModel):
    findings: List[Finding] = Field(default_factory=list,
                                    description="Every watchlist candidate you considered")
    summary: str = Field(..., description="One or two sentences on what you screened")
