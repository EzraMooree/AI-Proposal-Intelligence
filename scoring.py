"""Weighted scoring, mandatory gates, and the submission recommendation. Pure functions, no AI."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import CATEGORIES, DEFAULT_WEIGHTS, SUBMISSION_READY_SCORE
from .schemas import ClientCriterion, EvaluationReport, MandatoryResult

MANDATORY_MAP: dict[str, MandatoryResult] = {
    "Met": "Pass",
    "Partial": "Fail",
    "Missing": "Fail",
    "Unverified": "Unverified",
}


def normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {c: max(0.0, weights.get(c, 0.0)) * 100.0 / total for c in CATEGORIES}


def weights_from_client_criteria(criteria: list[ClientCriterion]) -> dict[str, float] | None:
    """Collapse the RFP's own criteria onto our six categories.
    Categories the client didn't mention keep a small floor so they still count (Response quality, etc.)."""
    if not criteria:
        return None
    w = {c: 0.0 for c in CATEGORIES}
    for c in criteria:
        w[c.maps_to] += c.weight_percent
    if sum(w.values()) <= 0:
        return None
    return normalize(w)


def overall_score(category_scores: dict[str, float], weights: dict[str, float]) -> float:
    w = normalize(weights)
    return round(sum(category_scores.get(c, 0.0) * w[c] / 100.0 for c in CATEGORIES), 1)


@dataclass
class Verdict:
    label: str  # "Submission-ready" | "Revisions recommended" | "Not submission-ready"
    color: str
    reason: str


def verdict(score: float, mandatory_fail: int, mandatory_unverified: int) -> Verdict:
    if mandatory_fail:
        return Verdict(
            "Not submission-ready",
            "#dc2626",
            f"{mandatory_fail} mandatory requirement(s) fail. A failed mandatory item can disqualify the bid regardless of score.",
        )
    if mandatory_unverified or score < SUBMISSION_READY_SCORE:
        bits = []
        if mandatory_unverified:
            bits.append(f"{mandatory_unverified} mandatory requirement(s) are unverified against the knowledge base")
        if score < SUBMISSION_READY_SCORE:
            bits.append(f"score is below the {SUBMISSION_READY_SCORE:.0f} readiness bar")
        return Verdict("Revisions recommended", "#d97706", "; ".join(bits).capitalize() + ".")
    return Verdict("Submission-ready", "#16a34a", "All mandatory requirements pass and the weighted score clears the bar. Final approval rests with the bid owner.")


def traceability_frame(report: EvaluationReport) -> pd.DataFrame:
    by_id = {a.requirement_id: a for a in report.assessments}
    rows = []
    for r in report.extraction.requirements:
        a = by_id.get(r.id)
        status = a.status if a else "Not assessed"
        pages = sorted({e.page for e in a.proposal_evidence}) if a else []
        kb = sorted({f"{e.document} p.{e.page}" for e in a.knowledge_base_evidence}) if a else []
        rows.append(
            {
                "ID": r.id,
                "Requirement": r.text,
                "Type": "Mandatory" if r.mandatory else "Desirable",
                "Category": r.category,
                "RFP page": r.page,
                "Status": status,
                "Mandatory result": MANDATORY_MAP.get(status, "Unverified") if r.mandatory else "",
                "Proposal evidence": _fmt_pages(pages) if pages else "No evidence found",
                "Evidence quote": a.proposal_evidence[0].quote if a and a.proposal_evidence else "",
                "Knowledge base support": "; ".join(kb) if kb else "None found",
                "Rationale": a.rationale if a else "",
                "Confidence": a.confidence if a else "",
            }
        )
    return pd.DataFrame(rows)


def _fmt_pages(pages: list[int]) -> str:
    if len(pages) == 1:
        return f"Page {pages[0]}"
    # compress consecutive runs: [22,23,24,30] -> "Pages 22–24, 30"
    runs, start, prev = [], pages[0], pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
            continue
        runs.append(f"{start}–{prev}" if start != prev else f"{start}")
        start = prev = p
    runs.append(f"{start}–{prev}" if start != prev else f"{start}")
    return "Pages " + ", ".join(runs)


def summarize(report: EvaluationReport, weights: dict[str, float]) -> dict:
    cats = {c.category: float(c.score) for c in report.holistic.category_scores}
    df = traceability_frame(report)
    mand = df[df["Type"] == "Mandatory"]
    n_pass = int((mand["Mandatory result"] == "Pass").sum())
    n_fail = int((mand["Mandatory result"] == "Fail").sum())
    n_unv = int((mand["Mandatory result"] == "Unverified").sum())
    score = overall_score(cats, weights)
    return {
        "score": score,
        "category_scores": cats,
        "mandatory_total": len(mand),
        "mandatory_pass": n_pass,
        "mandatory_fail": n_fail,
        "mandatory_unverified": n_unv,
        "verdict": verdict(score, n_fail, n_unv),
        "status_counts": df["Status"].value_counts().to_dict(),
    }
