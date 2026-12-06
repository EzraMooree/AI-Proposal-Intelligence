"""Pydantic models. Used both as Claude structured-output schemas and as the app's data model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "Requirements alignment",
    "Execution feasibility",
    "Innovation",
    "Business value",
    "Risk and governance",
    "Response quality",
]

CoverageStatus = Literal["Met", "Partial", "Missing", "Unverified"]
MandatoryResult = Literal["Pass", "Fail", "Unverified"]
Priority = Literal["High", "Medium", "Low"]


# ---------- Requirement extraction ----------

class Requirement(BaseModel):
    id: str = Field(description="Short stable id, e.g. 'R-4.2' using the RFP section number when present")
    section: str = Field(description="RFP section number or heading the requirement comes from")
    text: str = Field(description="The requirement, stated concisely in the client's terms")
    category: Category = Field(description="Which evaluation category this requirement mainly tests")
    mandatory: bool = Field(description="True if the RFP says must/shall/mandatory/pass-fail or disqualifying")
    page: int = Field(description="1-based page number in the RFP where the requirement appears")


class ClientCriterion(BaseModel):
    name: str = Field(description="Criterion name as written in the RFP")
    weight_percent: float = Field(description="Weight or points as a percent of the total")
    maps_to: Category = Field(description="Closest of the six evaluation categories")


class RequirementExtraction(BaseModel):
    rfp_title: str
    issuing_organization: str
    requirements: list[Requirement]
    client_evaluation_criteria: list[ClientCriterion] = Field(
        description="The RFP's own scoring criteria with weights; empty if the RFP does not state them"
    )


# ---------- Requirement assessment (traceability) ----------

class EvidenceRef(BaseModel):
    document: str = Field(description="File name of the document the evidence is from")
    page: int = Field(description="1-based page number")
    quote: str = Field(description="Short verbatim quote (under 40 words) supporting the finding")


class RequirementAssessment(BaseModel):
    requirement_id: str
    status: CoverageStatus = Field(
        description=(
            "Met: fully addressed. Partial: addressed incompletely or with weaker commitment than asked. "
            "Missing: not addressed. Unverified: the response claims it but the company knowledge base "
            "has no supporting evidence, or contradicts it."
        )
    )
    proposal_evidence: list[EvidenceRef] = Field(description="Where the draft response addresses it; empty if Missing")
    knowledge_base_evidence: list[EvidenceRef] = Field(
        description="Knowledge-base evidence that the company can actually deliver; empty if none"
    )
    rationale: str = Field(description="One or two sentences explaining the status")
    confidence: Literal["High", "Medium", "Low"]


class AssessmentBatch(BaseModel):
    assessments: list[RequirementAssessment]


# ---------- Holistic evaluation ----------

class CategoryScore(BaseModel):
    category: Category
    score: int = Field(description="0-100")
    rationale: str
    strengths: list[str]
    weaknesses: list[str]


class Recommendation(BaseModel):
    priority: Priority
    title: str
    detail: str
    related_requirement_ids: list[str]


class UnsupportedClaim(BaseModel):
    claim: str = Field(description="The claim as written in the response")
    page: int
    issue: Literal["Not in knowledge base", "Contradicts knowledge base", "Vague or unmeasurable"]
    explanation: str


class HolisticEvaluation(BaseModel):
    category_scores: list[CategoryScore]
    recommendations: list[Recommendation]
    unsupported_claims: list[UnsupportedClaim]
    executive_summary: str = Field(description="4-6 sentence summary of strengths, weaknesses and submission risk")
    generic_language_examples: list[str] = Field(
        description="Up to 5 phrases from the response that are generic boilerplate and could be more distinctive"
    )


# ---------- Final report assembled by the pipeline ----------

class EvaluationReport(BaseModel):
    mode: Literal["claude", "local", "demo"]
    model: str | None
    rfp_file: str
    response_file: str
    knowledge_base_files: list[str]
    extraction: RequirementExtraction
    assessments: list[RequirementAssessment]
    holistic: HolisticEvaluation
