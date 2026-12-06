"""Command-line evaluation.

  python evaluate.py --rfp sample_data/rfp_harbor_point_permitting.pdf \
      --response sample_data/response_weak.pdf --kb sample_data/kb_northbridge_capabilities.pdf \
      [--mode claude|demo] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from proposal_intel.config import DEFAULT_WEIGHTS, has_api_key
from proposal_intel.documents import load_any
from proposal_intel.pipeline import evaluate
from proposal_intel.scoring import summarize, traceability_frame, weights_from_client_criteria


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfp", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--kb", nargs="*", default=[])
    ap.add_argument("--mode", choices=["claude", "local", "demo"], default="claude" if has_api_key() else "demo")
    ap.add_argument("--out")
    a = ap.parse_args()

    load = lambda p, role: load_any(Path(p).read_bytes(), Path(p).name, role)  # noqa: E731
    report, meta = evaluate(
        load(a.rfp, "rfp"), load(a.response, "response"), [load(k, "kb") for k in a.kb], mode=a.mode, progress=print
    )
    weights = weights_from_client_criteria(report.extraction.client_evaluation_criteria) or DEFAULT_WEIGHTS
    s = summarize(report, weights)
    print(f"\nMode: {report.mode}  |  Embedding: {meta['embedding']}")
    print(f"Overall score: {s['score']}  ->  {s['verdict'].label}: {s['verdict'].reason}")
    print(f"Mandatory: {s['mandatory_pass']}/{s['mandatory_total']} pass, {s['mandatory_fail']} fail, {s['mandatory_unverified']} unverified")
    for c, v in s["category_scores"].items():
        print(f"  {c:<24} {v:>5.0f}  (weight {weights[c]:.0f}%)")
    print()
    df = traceability_frame(report)
    print(df[["ID", "Type", "Status", "Proposal evidence", "Knowledge base support"]].to_string(index=False))
    print("\nUnsupported claims:")
    for c in report.holistic.unsupported_claims:
        print(f"  p{c.page} [{c.issue}] {c.claim}")
    if meta.get("usage"):
        print("\nToken usage:", json.dumps(meta["usage"], indent=1))
    if a.out:
        Path(a.out).write_text(report.model_dump_json(indent=2))
        print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
