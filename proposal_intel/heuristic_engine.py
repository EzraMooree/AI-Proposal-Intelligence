"""Demo mode: a rule-based evaluator that needs no API key.

It exists so the app can be explored for free and so the pipeline can be tested offline.
It uses the same retrieval layer and returns the same Pydantic objects as the Claude engine,
but its judgments are shallow (similarity thresholds and keyword signals). The UI labels it clearly.
"""

from __future__ import annotations

import re
import statistics

from .config import TOP_K_KB, TOP_K_RESPONSE
from .documents import Document
from .retrieval import EvidenceIndex
from .schemas import (
    CategoryScore,
    ClientCriterion,
    EvidenceRef,
    HolisticEvaluation,
    Recommendation,
    Requirement,
    RequirementAssessment,
    RequirementExtraction,
    UnsupportedClaim,
)

# Similarity thresholds (cosine) for MiniLM / TF-IDF. Tuned on the bundled samples; rough by design.
THRESHOLDS = {
    "MiniLM (ChromaDB default)": {"met": 0.45, "partial": 0.33, "kb": 0.30},
    "TF-IDF (offline fallback)": {"met": 0.22, "partial": 0.12, "kb": 0.10},
}

CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Risk and governance", ("security", "soc 2", "fedramp", "compliance", "privacy", "risk", "audit", "governance", "residency", "backup", "disaster", "insurance", "accessib", "wcag")),
    ("Execution feasibility", ("experience", "implementation", "timeline", "schedule", "staff", "team", "support", "migration", "training", "reference", "month", "deliver", "personnel")),
    ("Innovation", ("ai", "automation", "innovative", "machine learning", "chatbot", "predictive", "analytics", "mobile")),
    ("Business value", ("cost", "roi", "savings", "outcome", "kpi", "performance measure", "efficien", "pricing", "value")),
    ("Response quality", ("page limit", "format", "executive summary", "organized")),
]

CRITERIA_MAP: list[tuple[str, tuple[str, ...]]] = [
    ("Execution feasibility", ("experience", "qualification", "past performance", "staff", "capacity")),
    ("Business value", ("cost", "price", "value")),
    ("Risk and governance", ("risk", "security", "compliance")),
    ("Innovation", ("innovation", "creativ")),
    ("Response quality", ("quality", "presentation", "clarity")),
    ("Requirements alignment", ("technical", "approach", "solution", "methodology", "requirement")),
]

HEADING = re.compile(r"^\s*(\d+)\.\s+([A-Z].{2,80})$")
REQ_LINE = re.compile(r"^\s*(\d+(?:\.\d+)+)\s+(.{20,})$")
MODAL = re.compile(r"\b(must|shall|required|should|is expected to|will be expected)\b", re.I)
MANDATORY = re.compile(r"\b(must|shall|mandatory|minimum qualification|pass/fail|disqualif)", re.I)
CRITERION = re.compile(r"^\s*(?:[-•*]\s*)?([A-Z][A-Za-z ,&/()-]{3,60}?)\s*[:\-–.]*\s*(\d{1,3})\s*(%|points|pts)", re.M)

GENERIC_PHRASES = (
    "best-in-class", "world-class", "cutting-edge", "state-of-the-art", "industry-leading", "seamless",
    "synergy", "robust solution", "leverage our expertise", "trusted partner", "holistic", "end-to-end solution",
    "next-generation", "unparalleled", "committed to excellence", "proven track record",
)

CERT = re.compile(r"\b(FedRAMP|StateRAMP|ISO\s?27001|ISO\s?9001|SOC\s?2(?:\s+Type\s+(?:II|2|I))?|CMMI(?:\s+Level\s+\d)?|HITRUST|PCI[\s-]DSS)\b", re.I)
COUNT = re.compile(r"\b(?:over|more than|nearly|almost)?\s*(\d{2,})\+?\s+((?:\w+\s+){0,2}?(?:clients|customers|implementations|municipalities|agencies|cities|counties|projects|consultants|engineers|employees))\b", re.I)
NEG_BEFORE = re.compile(r"\b(not|no longer|never|without|pursuing|seeking|working toward)\b(?:\W+\w+){0,3}\W*$", re.I)
NEG_AFTER = re.compile(r"^\W*(?:\w+\W+){0,4}?(in process|in progress|pending|planned|target)", re.I)


def _norm_cert(c: str) -> str:
    return re.sub(r"\s+", " ", c.lower()).replace("soc2", "soc 2").replace("iso27001", "iso 27001")[:6]


def _negated(sentence: str, start: int, end: int) -> bool:
    return bool(NEG_BEFORE.search(sentence[:start]) or NEG_AFTER.search(sentence[end:]))


def _category_for(text: str) -> str:
    t = text.lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if any(k in t for k in kws):
            return cat
    return "Requirements alignment"


def extract_requirements(rfp: Document) -> RequirementExtraction:
    reqs: list[Requirement] = []
    seen: set[str] = set()
    in_mandatory_section = False
    for page in rfp.pages:
        # Join wrapped lines: a requirement continues until a blank line or the next numbered item.
        lines = page.text.split("\n")
        merged: list[str] = []
        for line in lines:
            if REQ_LINE.match(line) or not merged or not line.strip():
                merged.append(line)
            else:
                merged[-1] = merged[-1].rstrip() + " " + line.strip()
        for line in merged:
            hm = HEADING.match(line)
            if hm and not REQ_LINE.match(line):
                in_mandatory_section = "mandatory" in hm.group(2).lower()
            m = REQ_LINE.match(line)
            if not m or not MODAL.search(m.group(2)):
                continue
            sec, text = m.group(1), m.group(2).strip()
            if sec in seen:
                continue
            seen.add(sec)
            reqs.append(
                Requirement(
                    id=f"R-{sec}",
                    section=sec,
                    text=text,
                    category=_category_for(text),
                    mandatory=in_mandatory_section or bool(re.search(r"\b(must|mandatory)\b", text, re.I)),
                    page=page.number,
                )
            )

    criteria: list[ClientCriterion] = []
    full = "\n".join(p.text for p in rfp.pages)
    for m in CRITERION.finditer(full):
        name, val, unit = m.group(1).strip(), float(m.group(2)), m.group(3)
        low = name.lower()
        maps = next((c for c, kws in CRITERIA_MAP if any(k in low for k in kws)), None)
        if maps and 0 < val <= 100:
            criteria.append(ClientCriterion(name=name, weight_percent=val, maps_to=maps))
    total = sum(c.weight_percent for c in criteria)
    if criteria and total > 0 and abs(total - 100) > 1:
        for c in criteria:
            c.weight_percent = round(c.weight_percent * 100 / total, 1)

    title = next((ln.strip() for ln in rfp.pages[0].text.split("\n") if ln.strip()), rfp.name)
    return RequirementExtraction(
        rfp_title=title[:120], issuing_organization="(detected in Claude mode)", requirements=reqs, client_evaluation_criteria=criteria
    )


def _quote(text: str, words: int = 35) -> str:
    w = text.replace("\n", " ").split()
    return " ".join(w[:words]) + ("…" if len(w) > words else "")


def assess(requirements: list[Requirement], index: EvidenceIndex) -> list[RequirementAssessment]:
    th = THRESHOLDS[index.embedding_name]
    out = []
    for r in requirements:
        rh = index.search(r.text, "response", TOP_K_RESPONSE)
        kh = index.search(r.text, "kb", TOP_K_KB)
        # Hybrid signal: good responses cross-reference RFP section numbers ("(RFP 4.2)").
        xref = re.compile(rf"(?<![\d.]){re.escape(r.section)}(?![\d])")
        best = max((h.score + (0.08 if xref.search(h.chunk.text) else 0.0) for h in rh), default=0.0)
        kb_best = kh[0].score if kh else 0.0
        if best >= th["met"]:
            status = "Met"
        elif best >= th["partial"]:
            status = "Partial"
        else:
            status = "Missing"
        needs_kb = r.category in ("Execution feasibility", "Risk and governance")
        if status != "Missing" and needs_kb and kb_best < th["kb"]:
            status = "Unverified"
        prop_ev = [EvidenceRef(document=h.chunk.doc_name, page=h.chunk.page, quote=_quote(h.chunk.text)) for h in rh[:2]] if status != "Missing" else []
        kb_ev = [EvidenceRef(document=h.chunk.doc_name, page=h.chunk.page, quote=_quote(h.chunk.text)) for h in kh[:1] if h.score >= th["kb"]]
        out.append(
            RequirementAssessment(
                requirement_id=r.id,
                status=status,
                proposal_evidence=prop_ev,
                knowledge_base_evidence=kb_ev,
                rationale=f"Demo mode: best response match similarity {best:.2f}, knowledge-base match {kb_best:.2f}.",
                confidence="Low",
            )
        )
    return out


def _unsupported_claims(response: Document, kb: list[Document]) -> list[UnsupportedClaim]:
    """Flag certification and count claims that the knowledge base doesn't support or contradicts."""
    kb_text = " ".join(p.text for d in kb for p in d.pages).replace("\n", " ")
    kb_sentences = re.split(r"(?<=[.!?;])\s+", kb_text)
    claims: list[UnsupportedClaim] = []
    for page in response.pages:
        for sent in re.split(r"(?<=[.!?])\s+", page.text.replace("\n", " ")):
            for m in CERT.finditer(sent):
                if _negated(sent, m.start(), m.end()):
                    continue  # the response itself says "not certified" / "pursuing": honest, not a claim
                key = _norm_cert(m.group(1))
                hits = [(ks, km) for ks in kb_sentences for km in CERT.finditer(ks) if _norm_cert(km.group(1)) == key]
                if not hits:
                    claims.append(UnsupportedClaim(claim=sent.strip()[:220], page=page.number, issue="Not in knowledge base",
                                                   explanation=f"No knowledge-base document mentions {m.group(1)}."))
                elif all(_negated(ks, km.start(), km.end()) for ks, km in hits):
                    claims.append(UnsupportedClaim(claim=sent.strip()[:220], page=page.number, issue="Contradicts knowledge base",
                                                   explanation=f'Knowledge base says: "{_quote(hits[0][0], 25)}"'))
            for m in COUNT.finditer(sent):
                n, noun = int(m.group(1)), m.group(2).split()[-1].lower()
                kb_nums = [int(x.group(1)) for ks in kb_sentences if noun.rstrip("s") in ks.lower()
                           for x in re.finditer(r"\b(\d{1,4})\b(?:\W+\w+){0,4}\W+" + re.escape(noun.rstrip("s")), ks, re.I)]
                if n in kb_nums:
                    continue
                if kb_nums:
                    claims.append(UnsupportedClaim(claim=sent.strip()[:220], page=page.number, issue="Contradicts knowledge base",
                                                   explanation=f"Response says {n} {noun}; knowledge base figures: {', '.join(map(str, sorted(set(kb_nums))))}."))
                else:
                    claims.append(UnsupportedClaim(claim=sent.strip()[:220], page=page.number, issue="Not in knowledge base",
                                                   explanation=f"No knowledge-base figure for {noun}."))
    uniq: dict[str, UnsupportedClaim] = {}
    for c in claims:
        uniq.setdefault(c.claim.lower()[:80] + c.explanation[:30], c)
    return list(uniq.values())[:15]


POINTS = {"Met": 100, "Partial": 55, "Unverified": 50, "Missing": 0}


def holistic(extraction: RequirementExtraction, assessments: list[RequirementAssessment], response: Document, kb: list[Document]) -> HolisticEvaluation:
    by_id = {r.id: r for r in extraction.requirements}
    text = " ".join(p.text for p in response.pages)
    low = text.lower()

    def cat_mean(cat: str, default: float) -> float:
        vals = [POINTS[a.status] for a in assessments if by_id.get(a.requirement_id) and by_id[a.requirement_id].category == cat]
        return statistics.mean(vals) if vals else default

    overall_cov = statistics.mean([POINTS[a.status] for a in assessments]) if assessments else 0
    quantified = len(re.findall(r"\b\d+(?:\.\d+)?\s?%|\$\s?\d|\b\d+\s?(?:hours|days|minutes)\b", text))
    generic = [p for p in GENERIC_PHRASES if p in low]
    claims = _unsupported_claims(response, kb)
    sentences = [s for s in re.split(r"[.!?]\s", text) if s.strip()]
    avg_len = statistics.mean(len(s.split()) for s in sentences) if sentences else 30

    scores = {
        "Requirements alignment": overall_cov,
        "Execution feasibility": cat_mean("Execution feasibility", overall_cov) - 6 * len(claims),
        "Innovation": 0.5 * cat_mean("Innovation", overall_cov) + min(40, 8 * low.count("automat") + 8 * low.count(" ai ")) - 5 * len(generic),
        "Business value": 0.4 * cat_mean("Business value", overall_cov) + min(60, 6 * quantified),
        "Risk and governance": cat_mean("Risk and governance", overall_cov) + (8 if "mitigation" in low else 0) - 4 * len(claims),
        "Response quality": 95 - 6 * len(generic) - max(0, avg_len - 22) * 2,
    }
    cat_scores = [
        CategoryScore(
            category=c,
            score=int(max(0, min(100, round(v)))),
            rationale="Demo-mode heuristic based on requirement coverage and text signals. Run with Claude for a reasoned score.",
            strengths=[],
            weaknesses=[],
        )
        for c, v in scores.items()
    ]

    recs: list[Recommendation] = []
    for a in assessments:
        r = by_id.get(a.requirement_id)
        if not r:
            continue
        if r.mandatory and a.status in ("Missing", "Partial"):
            recs.append(Recommendation(priority="High", title=f"Address mandatory requirement {r.id}", detail=f"{r.text} (status: {a.status}).", related_requirement_ids=[r.id]))
        elif r.mandatory and a.status == "Unverified":
            recs.append(Recommendation(priority="High", title=f"Back up {r.id} with company evidence", detail=f"The response addresses '{r.text}' but the knowledge base does not support it.", related_requirement_ids=[r.id]))
    recs = recs[:5]  # leave room for claim and language fixes
    for c in claims[:2]:
        recs.append(Recommendation(priority="Medium", title="Verify or remove an unsupported claim", detail=f"Page {c.page}: \"{c.claim}\". {c.explanation}", related_requirement_ids=[]))
    if generic:
        recs.append(Recommendation(priority="Low", title="Replace generic language", detail="Swap boilerplate (" + ", ".join(generic[:4]) + ") for client-specific commitments with numbers.", related_requirement_ids=[]))

    met = sum(1 for a in assessments if a.status == "Met")
    summary = (
        f"Demo-mode summary. {met} of {len(assessments)} extracted requirements appear to be addressed, "
        f"{sum(1 for a in assessments if a.status == 'Missing')} appear missing, and {len(claims)} claims could not be matched to the knowledge base. "
        "These findings come from text similarity, not reasoning; run in Claude mode before relying on them."
    )
    return HolisticEvaluation(
        category_scores=cat_scores,
        recommendations=recs[:8],
        unsupported_claims=claims,
        executive_summary=summary,
        generic_language_examples=generic[:5],
    )
