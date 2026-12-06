"""AI Proposal Intelligence: Streamlit app.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from proposal_intel.config import CATEGORIES, CATEGORY_DESCRIPTIONS, DEFAULT_WEIGHTS, MODEL, has_api_key
from proposal_intel.documents import load_any
from proposal_intel.schemas import EvaluationReport
from proposal_intel.scoring import normalize, summarize, traceability_frame, weights_from_client_criteria

load_dotenv()
SAMPLES = Path(__file__).parent / "sample_data"
SAMPLE_SETS = {
    "Strong draft response": "response_strong.pdf",
    "Weak draft response": "response_weak.pdf",
}

# Status palette (fixed; always shown with an icon + label, never color alone)
STATUS_STYLE = {
    "Met": ("#0aac23", "✅"),
    "Pass": ("#0aac23", "✅"),
    "Partial": ("#fbb315", "🟡"),
    "Unverified": ("#f18a59", "❔"),
    "Missing": ("#dc3c3d", "❌"),
    "Fail": ("#dc3c3d", "❌"),
}
SERIES_BLUE = "#257de0"

st.set_page_config(page_title="AI Proposal Intelligence", page_icon="📑", layout="wide")
st.markdown(
    """<style>
    .tile {border:1px solid #e5e7eb;border-radius:10px;padding:14px 18px;background:#fff;height:100%}
    .tile .lbl {color:#666;font-size:0.85rem;margin-bottom:2px}
    .tile .val {color:#191919;font-size:2.2rem;font-weight:650;line-height:1.1}
    .tile .sub {color:#666;font-size:0.85rem;margin-top:4px}
    .badge {display:inline-block;padding:3px 10px;border-radius:999px;color:#fff;font-weight:600;font-size:0.85rem}
    .rec {border-left:4px solid #d1d5db;padding:6px 12px;margin-bottom:10px}
    .rec.High {border-color:#dc3c3d} .rec.Medium {border-color:#fbb315} .rec.Low {border-color:#84b9f3}
    </style>""",
    unsafe_allow_html=True,
)


# ---------------- sidebar ----------------

def sidebar() -> tuple[str, dict[str, float] | None]:
    st.sidebar.title("📑 Proposal Intelligence")
    st.sidebar.caption("Pre-submission QA for RFP & RFI responses")

    key = has_api_key()
    from proposal_intel.local_engine import LOCAL_URL, local_server_status

    local_ok, local_models = local_server_status()
    engines = ["Claude (best quality, paid API)", "Local model (free, LM Studio)", "Demo mode (no AI, rule-based)"]
    mode_label = st.sidebar.radio(
        "Evaluation engine",
        engines,
        index=0 if key else (1 if local_ok else 2),
        help="Claude: hosted model, billed per use. Local: a model running on your own computer, free but slower and less accurate. "
        "Demo: text similarity and keyword rules, no AI.",
    )
    mode = {engines[0]: "claude", engines[1]: "local", engines[2]: "demo"}[mode_label]
    if mode == "local":
        if local_ok and local_models:
            st.sidebar.success(f"Local server running · `{local_models[0]}`")
        elif local_ok:
            st.sidebar.warning("LM Studio server is running but no model is loaded.")
        else:
            st.sidebar.error(f"No local model server at {LOCAL_URL}. In LM Studio: load a model, then Developer → Start Server.")
    if mode == "claude":
        if key:
            st.sidebar.success(f"Credentials found · model `{MODEL}`")
        else:
            st.sidebar.error("No Anthropic credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY in a .env file, then restart.")

    st.sidebar.divider()
    st.sidebar.subheader("Evaluation weights")
    report: EvaluationReport | None = st.session_state.get("report")
    client_w = weights_from_client_criteria(report.extraction.client_evaluation_criteria) if report else None
    options = (["Client's RFP criteria"] if client_w else []) + ["Default framework", "Custom"]
    source = st.sidebar.radio("Weight source", options, key=f"weight_source_{len(options)}")

    if source == "Client's RFP criteria":
        weights = client_w
        st.sidebar.caption("Taken from the RFP's own evaluation criteria, mapped onto the six categories.")
    elif source == "Default framework":
        weights = dict(DEFAULT_WEIGHTS)
    else:
        if st.sidebar.button("Reset to defaults"):
            for c in CATEGORIES:
                st.session_state[f"w_{c}"] = int(DEFAULT_WEIGHTS[c])
        weights = {}
        for c in CATEGORIES:
            weights[c] = st.sidebar.slider(c, 0, 60, int(st.session_state.get(f"w_{c}", DEFAULT_WEIGHTS[c])), 5, key=f"w_{c}", help=CATEGORY_DESCRIPTIONS[c])
        total = sum(weights.values())
        st.sidebar.caption(f"Combined weights: **{total}%**" + ("" if total == 100 else " · scaled to 100% when scoring"))

    for c, w in normalize(weights).items():
        if source != "Custom":
            st.sidebar.caption(f"{c}: {w:.0f}%")
    return mode, weights


# ---------------- input + run ----------------

def inputs(mode: str) -> None:
    st.header("AI Proposal Intelligence")
    st.caption("Evaluates a draft RFP/RFI response against the client's requirements and your company knowledge base, before you submit.")

    src = st.radio("Documents", ["Use sample documents", "Upload my own", "Load a saved report (.json)"], horizontal=True)
    rfp = response = None
    kb = []
    if src == "Use sample documents":
        choice = st.selectbox("Sample draft response", list(SAMPLE_SETS))
        st.caption(
            "Fictional City of Harbor Point permitting RFP, fictional vendor knowledge base, and a deliberately strong or weak draft. "
            "All synthetic; see `scripts/sample_content.py` for the planted gaps."
        )
        rfp = load_any((SAMPLES / "rfp_harbor_point_permitting.pdf").read_bytes(), "rfp_harbor_point_permitting.pdf", "rfp")
        response = load_any((SAMPLES / SAMPLE_SETS[choice]).read_bytes(), SAMPLE_SETS[choice], "response")
        kb = [load_any((SAMPLES / "kb_northbridge_capabilities.pdf").read_bytes(), "kb_northbridge_capabilities.pdf", "kb")]
    elif src == "Upload my own":
        c1, c2, c3 = st.columns(3)
        f_rfp = c1.file_uploader("1 · Client RFP / RFI", type=["pdf", "txt", "md"])
        f_resp = c2.file_uploader("2 · Draft response", type=["pdf", "txt", "md"])
        f_kb = c3.file_uploader("3 · Company knowledge base", type=["pdf", "txt", "md"], accept_multiple_files=True,
                                help="Capability statements, case studies, certifications, CVs, delivery records.")
        try:
            if f_rfp:
                rfp = load_any(f_rfp.getvalue(), f_rfp.name, "rfp")
            if f_resp:
                response = load_any(f_resp.getvalue(), f_resp.name, "response")
            kb = [load_any(f.getvalue(), f.name, "kb") for f in f_kb or []]
        except ValueError as exc:
            st.error(str(exc))
            return
        if f_rfp and f_resp and not kb:
            st.warning("No knowledge base uploaded: the evaluator can check what the proposal claims, but not whether the company can deliver it.")
    else:
        f = st.file_uploader("Saved report", type=["json"])
        if f:
            data = json.loads(f.getvalue())
            st.session_state["report"] = EvaluationReport.model_validate(data.get("report", data))
            st.session_state["meta"] = {}
        return

    ready = rfp is not None and response is not None
    if ready:
        st.caption(f"RFP: {rfp.name} ({rfp.page_count} pp) · Response: {response.name} ({response.page_count} pp) · Knowledge base: {', '.join(d.name for d in kb) or 'none'}")
    disabled = not ready or (mode == "claude" and not has_api_key())
    if mode == "local" and ready:
        st.caption("Local models can take several minutes per evaluation on a laptop.")
    if st.button("Run evaluation", type="primary", disabled=disabled):
        from proposal_intel.pipeline import evaluate

        try:
            with st.status("Evaluating proposal…", expanded=True) as status:
                report, meta = evaluate(rfp, response, kb, mode=mode, progress=lambda m: status.write(m))
                status.update(label="Evaluation complete", state="complete", expanded=False)
            st.session_state["report"] = report
            st.session_state["meta"] = meta
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - surface any failure to the user
            st.error(f"Evaluation failed: {exc}")


# ---------------- results ----------------

def tile(label: str, value: str, sub: str = "", extra: str = "") -> str:
    return f'<div class="tile"><div class="lbl">{label}</div><div class="val">{value}</div>{extra}<div class="sub">{sub}</div></div>'


def dashboard(report: EvaluationReport, weights: dict[str, float]) -> None:
    s = summarize(report, weights)
    v = s["verdict"]
    w = normalize(weights)

    if report.mode == "local":
        st.info(f"Evaluated by a local model ({report.model}). Local models are smaller than Claude; double-check important findings.", icon="ℹ️")
    if report.mode == "demo":
        st.info("Demo mode results: rule-based text matching, not AI reasoning. Use Claude mode for a real evaluation.", icon="ℹ️")

    c1, c2, c3 = st.columns([1.1, 1, 1.3])
    c1.markdown(tile("Overall proposal score", f"{s['score']:.1f}<span style='font-size:1rem;color:#666'> / 100</span>",
                     extra=f'<span class="badge" style="background:{v.color}">{v.label}</span>'), unsafe_allow_html=True)
    mt = s["mandatory_total"]
    c2.markdown(tile("Mandatory requirements", f"{s['mandatory_pass']}/{mt}",
                     f"✅ {s['mandatory_pass']} pass · ❌ {s['mandatory_fail']} fail · ❔ {s['mandatory_unverified']} unverified"), unsafe_allow_html=True)
    sc = s["status_counts"]
    c3.markdown(tile("All requirements", str(sum(sc.values())),
                     " · ".join(f"{STATUS_STYLE[k][1]} {sc.get(k, 0)} {k.lower()}" for k in ["Met", "Partial", "Unverified", "Missing"])), unsafe_allow_html=True)
    st.caption(f"**Why:** {v.reason}")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Evaluation breakdown")
        cats = list(reversed(CATEGORIES))
        vals = [s["category_scores"].get(c, 0) for c in cats]
        fig = go.Figure(
            go.Bar(
                x=vals, y=[f"{c}  ({w[c]:.0f}%)" for c in cats], orientation="h",
                marker=dict(color=SERIES_BLUE, cornerradius=4), width=0.55,
                text=[f"{x:.0f}" for x in vals], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>Score %{x:.0f}/100<extra></extra>",
            )
        )
        fig.update_layout(
            height=320, margin=dict(l=0, r=30, t=10, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
            xaxis=dict(range=[0, 100], gridcolor="#eee", zeroline=False, title=None), yaxis=dict(title=None),
            font=dict(color="#191919"), showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Bar = category score out of 100. Percent in brackets = weight in the overall score.")
        with st.expander("Category rationale"):
            for c in report.holistic.category_scores:
                st.markdown(f"**{c.category} · {c.score}/100**  \n{c.rationale}")
                if c.strengths:
                    st.markdown("Strengths: " + "; ".join(c.strengths))
                if c.weaknesses:
                    st.markdown("Weaknesses: " + "; ".join(c.weaknesses))
    with right:
        st.subheader("Priority recommendations")
        for r in report.holistic.recommendations:
            ids = f" · {', '.join(r.related_requirement_ids)}" if r.related_requirement_ids else ""
            st.markdown(f'<div class="rec {r.priority}"><b>{r.title}</b><br><span style="color:#666;font-size:0.8rem">{r.priority} priority{ids}</span><br>{r.detail}</div>', unsafe_allow_html=True)

    st.subheader("Executive summary")
    st.write(report.holistic.executive_summary)


def matrix(report: EvaluationReport) -> None:
    df = traceability_frame(report)
    st.subheader("Requirement traceability matrix")
    st.caption("Every client requirement, where the draft addresses it (page), and whether the knowledge base backs it up.")
    f1, f2, f3 = st.columns(3)
    status = f1.multiselect("Status", ["Met", "Partial", "Unverified", "Missing"], default=[])
    typ = f2.multiselect("Type", ["Mandatory", "Desirable"], default=[])
    cat = f3.multiselect("Category", CATEGORIES, default=[])
    view = df
    if status:
        view = view[view["Status"].isin(status)]
    if typ:
        view = view[view["Type"].isin(typ)]
    if cat:
        view = view[view["Category"].isin(cat)]
    shown = view.copy()
    shown["Status"] = shown["Status"].map(lambda x: f"{STATUS_STYLE.get(x, ('', ''))[1]} {x}")
    shown["Mandatory result"] = shown["Mandatory result"].map(lambda x: f"{STATUS_STYLE[x][1]} {x}" if x else "")
    st.dataframe(
        shown[["ID", "Requirement", "Type", "Status", "Mandatory result", "Proposal evidence", "Knowledge base support", "RFP page", "Category"]],
        hide_index=True, use_container_width=True, height=min(640, 40 + 35 * len(shown)),
        column_config={"Requirement": st.column_config.TextColumn(width="large")},
    )
    st.download_button("Download matrix (CSV)", df.to_csv(index=False).encode(), "traceability_matrix.csv", "text/csv")

    st.subheader("Requirement detail")
    rid = st.selectbox("Requirement", df["ID"].tolist(), format_func=lambda i: f"{i} · {df.set_index('ID').loc[i, 'Requirement'][:90]}")
    a = next((x for x in report.assessments if x.requirement_id == rid), None)
    r = next(x for x in report.extraction.requirements if x.id == rid)
    st.markdown(f"**{r.id}** (RFP section {r.section}, page {r.page}, {'mandatory' if r.mandatory else 'desirable'}): {r.text}")
    if a:
        st.markdown(f"**Status:** {STATUS_STYLE[a.status][1]} {a.status} · confidence {a.confidence}  \n{a.rationale}")
        for e in a.proposal_evidence:
            st.markdown(f"> {e.quote}  \n— *{e.document}, page {e.page}*")
        for e in a.knowledge_base_evidence:
            st.markdown(f"> {e.quote}  \n— *Knowledge base: {e.document}, page {e.page}*")


def claims(report: EvaluationReport) -> None:
    st.subheader("Unsupported or unverified claims")
    st.caption("Credentials, figures and commitments in the draft that the company knowledge base does not support.")
    if not report.holistic.unsupported_claims:
        st.success("No unsupported claims found.")
    for c in report.holistic.unsupported_claims:
        icon = "❌" if c.issue == "Contradicts knowledge base" else "❔"
        st.markdown(f"{icon} **{c.issue}** · page {c.page}  \n> {c.claim}  \n{c.explanation}")
    st.subheader("Generic language")
    if report.holistic.generic_language_examples:
        st.write("Phrases a competitor could have written. Replace them with client-specific, measurable commitments:")
        st.markdown(" ".join(f"`{p}`" for p in report.holistic.generic_language_examples))
    else:
        st.write("None flagged.")


def details(report: EvaluationReport, weights: dict[str, float]) -> None:
    ex = report.extraction
    st.subheader("Extracted requirements")
    st.caption(f"{ex.rfp_title} · {ex.issuing_organization}")
    st.dataframe(pd.DataFrame([r.model_dump() for r in ex.requirements]), hide_index=True, use_container_width=True)
    if ex.client_evaluation_criteria:
        st.subheader("Client's evaluation criteria (from the RFP)")
        st.dataframe(pd.DataFrame([c.model_dump() for c in ex.client_evaluation_criteria]), hide_index=True)
    meta = st.session_state.get("meta") or {}
    if meta:
        st.subheader("Run details")
        st.write(f"Engine: **{report.mode}**{' · ' + report.model if report.model else ''} · Retrieval embedding: {meta.get('embedding')} · {meta.get('chunks')} chunks indexed")
        if meta.get("usage"):
            st.dataframe(pd.DataFrame(meta["usage"]), hide_index=True)
    s = summarize(report, weights)
    export = {"summary": {k: (v.__dict__ if k == "verdict" else v) for k, v in s.items()}, "weights": normalize(weights), "report": json.loads(report.model_dump_json())}
    st.download_button("Download full report (JSON)", json.dumps(export, indent=2).encode(), "proposal_evaluation.json", "application/json")
    st.caption("A saved report can be loaded again later without re-running the evaluation.")


def main() -> None:
    mode, weights = sidebar()
    inputs(mode)
    report: EvaluationReport | None = st.session_state.get("report")
    if not report:
        return
    st.divider()
    st.caption(f"Evaluated **{report.response_file}** against **{report.rfp_file}**")
    t1, t2, t3, t4 = st.tabs(["Dashboard", "Traceability matrix", "Claims & language", "Requirements & export"])
    with t1:
        dashboard(report, weights)
    with t2:
        matrix(report)
    with t3:
        claims(report)
    with t4:
        details(report, weights)


main()
