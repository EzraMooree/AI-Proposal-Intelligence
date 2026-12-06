# AI Proposal Intelligence | Enterprise RFP & RFI Evaluation

An AI-powered enterprise proposal evaluation platform that assesses RFP and RFI responses against client requirements, evaluates delivery feasibility, identifies compliance gaps, and recommends opportunities for innovation and competitive differentiation prior to submission.

It acts as an independent internal QA reviewer: upload the client's RFP, your draft response and your company knowledge base, and get a weighted scorecard, pass/fail checks on mandatory requirements, a requirement traceability matrix with page citations, and a prioritized fix list.

> **Status:** v0.1 (Weeks 1–2 scope plus a first dashboard). See the roadmap below.

---



## Why

Bid teams lose deals for avoidable reasons: a missed mandatory requirement, an implementation timeline that was never stated, a certification the company does not actually hold, or generic copy that any competitor could have written. Reviewing a 40-page response against a 60-page RFP by hand is slow and inconsistent. This tool makes the first review pass fast, evidence-based and repeatable, and leaves the go/no-go decision with a human.

## What it does

| Feature | How |
|---|---|
| **Document ingestion** | PyMuPDF extracts text page by page, so every finding can cite a page. PDF, TXT and Markdown. |
| **Requirement extraction** | Claude reads the RFP and returns atomic requirements, each tagged mandatory/desirable, mapped to a category, with its section and page. It also extracts the client's own evaluation criteria and weights. |
| **Evidence retrieval (RAG)** | The draft response and knowledge base are chunked (chunks never cross pages) and indexed in ChromaDB. For each requirement, the top response and knowledge-base passages are retrieved and given to the model. |
| **Requirement assessment** | Each requirement is marked **Met / Partial / Missing / Unverified**, with verbatim quotes and page numbers from the response and from the knowledge base. *Unverified* means the proposal claims it but the company's own records don't back it up. |
| **Mandatory gate** | Mandatory requirements are scored separately as **Pass / Fail / Unverified**. Any failure makes the proposal *Not submission-ready*, whatever its score. |
| **Weighted scorecard** | Six categories scored 0–100 and combined with weights. Weights default to the framework below, are replaced by the RFP's own criteria when it states them, and can be adjusted live in the sidebar without re-running the AI. |
| **Hallucination / claim check** | Flags credentials, client counts, certifications and figures in the response that the knowledge base does not support or contradicts. |
| **Recommendations & summary** | Prioritized fixes tied to requirement IDs, generic-language examples, and an executive summary for the bid director. |
| **Export** | Traceability matrix as CSV; full report as JSON (can be reloaded later without re-running). |

## Application Demonstration 

### Application Preview 

The application provides a centralized interface for
evaluating RFP and RFI responses against client
requirements and organizational capabilities. Users
can select an evaluation engine, upload documents,
and customize evaluation weights. The customization
helps when trying to achieve or push different types
of solutions to a client. Which is something that a 
lot of firms are having trouble with when it comes to 
agentic and generative solutions. 

<img width="2760" height="996" alt="application-overview" src="https://github.com/user-attachments/assets/bd4d2467-51cf-4a49-934e-257ea25b07ec" />

   
 

### Default grading framework

| Category | Weight | What is evaluated |
|---|---|---|
| Requirements alignment | 30% | Does the response address everything requested? |
| Execution feasibility | 25% | Can the company demonstrate its ability to deliver? |
| Innovation | 15% | Does the solution provide meaningful differentiation? |
| Business value | 15% | Does it communicate ROI and measurable outcomes? |
| Risk and governance | 10% | Are implementation risks and controls addressed? |
| Response quality | 5% | Is the proposal clear, professional and persuasive? |

Verdict rules (`proposal_intel/scoring.py`): any mandatory **Fail** → *Not submission-ready*; any mandatory **Unverified** or score below 80 → *Revisions recommended*; otherwise *Submission-ready (pending human approval)*.

## Architecture

```
 Client RFP ─┐                         ┌─> 1. Requirement extraction ──> RequirementExtraction (Pydantic)
 Draft resp ─┼─> PyMuPDF (page text) ──┤
 Company KB ─┘          │              ├─> 2. Per-requirement assessment ─> RequirementAssessment[]
                        ▼              │       (RAG evidence from ChromaDB + full docs)
              Chunker (page-bounded)   └─> 3. Holistic evaluation ──────> HolisticEvaluation
                        │                                                 (scores, recs, claims)
                        ▼                                    │
              ChromaDB (MiniLM embeddings)                   ▼
                                                 Scoring engine (pure Python)
                                                 weights · mandatory gate · verdict
                                                             │
                                                             ▼
                                              Streamlit + Plotly dashboard
```

- **LLM:** Claude (`claude-opus-5-5` by default) via the official `anthropic` SDK, using structured outputs (`output_format=<Pydantic model>`), so every response is schema-validated.
- **Prompt caching:** all three steps share one system prompt containing the documents, marked `cache_control: ephemeral`. The documents are paid for in full once and read from cache by the later calls.
- **Large documents:** if the response plus knowledge base exceed ~600k characters, they are left out of the prompt and the model works from retrieved chunks only.
- **Refusal fallback:** requests opt into the API's server-side fallback (`fallbacks="default"`), so a rare safety-classifier decline is retried on another model instead of failing.
- **Three engines, one pipeline:** the same prompts and Pydantic schemas run on **Claude** (best quality, paid API), a **local model** through LM Studio or Ollama (free, offline, weaker), or **demo mode** (no AI).
- **Demo mode:** a rule-based engine (`heuristic_engine.py`) runs the same pipeline with no API key, using similarity thresholds and keyword rules. It is useful for trying the UI and for offline tests, but it is shallow and the UI says so.

```
AI-Proposal-Intelligence/
├── app.py                      Streamlit app
├── evaluate.py                 Command-line runner
├── proposal_intel/
│   ├── config.py               Categories, weights, model settings
│   ├── schemas.py              Pydantic models (also the Claude output schemas)
│   ├── documents.py            PDF/text extraction with page tracking, chunking
│   ├── retrieval.py            ChromaDB index (MiniLM, TF-IDF fallback when offline)
│   ├── claude_engine.py        Claude prompts and calls
│   ├── local_engine.py         Same prompts on a local model (LM Studio / Ollama)
│   ├── heuristic_engine.py     No-API demo engine
│   ├── scoring.py              Weighted score, mandatory gate, traceability table
│   └── pipeline.py             Orchestration
├── scripts/
│   ├── sample_content.py       Synthetic RFP, knowledge base, strong & weak responses
│   └── make_sample_data.py     Renders them to PDF
├── sample_data/                Generated PDFs
└── tests/                      Offline tests (pytest)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in demo mode if no AI engine is available.

**Free: run a local model with LM Studio**

1. Install [LM Studio](https://lmstudio.ai) and download an instruct model. On a MacBook Air, a 4B to 8B model in 4-bit works (e.g. Qwen3 4B or 8B).
2. Load it with a context length of **32k or more**.
3. Start the server: Developer tab → Start Server, or `lms server start` in Terminal.
4. In the app, pick **Local model (free, LM Studio)**. From the command line: `python evaluate.py ... --mode local`.

Local mode runs in **fast mode** by default, built for 8 GB laptops: requirements come from the rule-based extractor when the RFP is numbered, the model only sees 2 retrieved passages per requirement (4 requirements per call), and each answer is capped at 2,500 tokens. Set `PI_LOCAL_FAST=0` to send whole documents instead (better, much slower). Smaller models such as Qwen3 1.7B run several times faster than 4B ones but judge less reliably.

Settings (optional): `PI_LOCAL_URL` (default `http://localhost:1234/v1`; Ollama is `http://localhost:11434/v1`) and `PI_LOCAL_MODEL` (default: the first loaded model). Expect a few minutes per evaluation and weaker judgments than Claude.

**Best quality: Claude** (billed per use; a sample evaluation should cost well under $1)

```bash
ant auth login            # browser sign-in to a Claude Console account, or:
cp .env.example .env      # and set ANTHROPIC_API_KEY=... in .env (never commit it)
```

Command line:

```bash
python evaluate.py --rfp sample_data/rfp_harbor_point_permitting.pdf \
  --response sample_data/response_weak.pdf --kb sample_data/kb_northbridge_capabilities.pdf \
  --mode claude --out weak_report.json
```

Tests (offline, no API calls): `pytest -q`

The first run downloads ChromaDB's MiniLM embedding model (~80 MB). Without internet access the app falls back to TF-IDF embeddings automatically.

## Test data

All sample documents are **synthetic** and live in `scripts/sample_content.py`:

- **RFP:** *City of Harbor Point (fictional), RFP-2026-117, Permitting and Licensing Platform Modernization.* Modelled on the structure of real US municipal RFPs: numbered mandatory requirements (non-compliance = non-responsive), desirable functional requirements, and published evaluation weights.
- **Knowledge base:** *Northbridge Civic Systems (fictional)*, with capabilities, certifications (SOC 2 Type II: yes; FedRAMP: no; StateRAMP: in process; ISO 27001: no), support model, and nine documented implementations.
- **Strong response:** addresses every requirement with section cross-references, a month-by-month schedule, KPIs, a risk plan, and only claims the knowledge base supports.
- **Weak response:** deliberately planted failures: no implementation timeline (4.2), no dedicated support team (4.6), "FedRAMP authorized" and "ISO 27001 certified" (both contradicted by the KB), "over 50 municipal implementations" (KB says 9), no KPIs, and heavy boilerplate.

The tests check that the evaluator catches these. To test on real documents, public RFPs are available from [SAM.gov](https://sam.gov/) and most state and city procurement portals. Do not use confidential client or employer bid material.

## Roadmap

- [x] **Week 1:** PDF upload, page-aware extraction, requirement identification
- [x] **Week 2:** AI grading engine, mandatory gate, requirement traceability matrix
- [x] Dashboard with adjustable weights (pulled forward from Week 3)
- [ ] **Week 3:** persistent company knowledge base (ingest once, reuse across bids), deeper delivery-feasibility checks (staffing, timelines vs. past delivery), financial feasibility
- [ ] **Week 4:** version comparison (did revisions improve the score?), evaluation harness on a labelled set of strong/weak responses, deployment (AWS App Runner or ECS)
- [ ] Go/No-Go recommendation report export (PDF)

## Limitations

- Scanned PDFs need OCR first (e.g. `ocrmypdf`).
- Scores are an aid to human reviewers, not a substitute; the final go/no-go stays with the bid owner.
- Demo mode is a rough rule-based approximation and will misjudge nuanced requirements.
