"""End-to-end evaluation pipeline used by the Streamlit app and the CLI."""

from __future__ import annotations

from typing import Callable

from .config import MODEL
from .documents import Document, chunk_document
from .retrieval import EvidenceIndex
from .schemas import EvaluationReport

Progress = Callable[[str], None] | None


def evaluate(
    rfp: Document,
    response: Document,
    kb: list[Document],
    mode: str = "claude",
    progress: Progress = None,
    model: str = MODEL,
) -> tuple[EvaluationReport, dict]:
    """Run the full evaluation. Returns the report and run metadata (embedding used, token usage)."""
    say = progress or (lambda _m: None)

    say("Indexing the draft response and knowledge base")
    chunks = chunk_document(response) + [c for d in kb for c in chunk_document(d)]
    index = EvidenceIndex(chunks)
    meta: dict = {"embedding": index.embedding_name, "chunks": len(chunks)}

    if mode in ("claude", "local"):
        if mode == "claude":
            from .claude_engine import ClaudeEngine

            engine = ClaudeEngine(model=model)
        else:
            from .local_engine import LocalEngine

            engine = LocalEngine()
        system, full_context = engine.build_system(rfp, response, kb)
        meta["full_context"] = full_context
        say("Extracting client requirements from the RFP")
        extraction = engine.extract_requirements(system, rfp)
        assessments = engine.assess_requirements(system, extraction.requirements, index, response.name, progress=say)
        say("Scoring categories and drafting recommendations")
        holistic = engine.holistic(system, extraction, assessments, response.name)
        meta["usage"] = engine.usage
        model = engine.model
    else:
        from . import heuristic_engine as h

        say("Extracting requirements (demo mode)")
        extraction = h.extract_requirements(rfp)
        say("Matching requirements to evidence (demo mode)")
        assessments = h.assess(extraction.requirements, index)
        say("Scoring (demo mode)")
        holistic = h.holistic(extraction, assessments, response, kb)

    report = EvaluationReport(
        mode=mode if mode in ("claude", "local") else "demo",
        model=model if mode in ("claude", "local") else None,
        rfp_file=rfp.name,
        response_file=response.name,
        knowledge_base_files=[d.name for d in kb],
        extraction=extraction,
        assessments=assessments,
        holistic=holistic,
    )
    return report, meta
