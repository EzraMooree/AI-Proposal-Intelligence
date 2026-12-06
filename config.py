"""Central configuration: categories, default weights and model settings."""

from __future__ import annotations

import os

# The six evaluation categories and their default weights (percent).
# These are overridden by the client's own evaluation criteria when the RFP states them.
CATEGORIES: list[str] = [
    "Requirements alignment",
    "Execution feasibility",
    "Innovation",
    "Business value",
    "Risk and governance",
    "Response quality",
]

DEFAULT_WEIGHTS: dict[str, float] = {
    "Requirements alignment": 30.0,
    "Execution feasibility": 25.0,
    "Innovation": 15.0,
    "Business value": 15.0,
    "Risk and governance": 10.0,
    "Response quality": 5.0,
}

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "Requirements alignment": "Does the response address everything the client requested?",
    "Execution feasibility": "Can the company demonstrate, with evidence, its ability to deliver?",
    "Innovation": "Does the solution offer meaningful, specific differentiation?",
    "Business value": "Does it communicate ROI and measurable outcomes?",
    "Risk and governance": "Are implementation risks, controls and compliance addressed?",
    "Response quality": "Is the proposal clear, professional and persuasive?",
}

# Recommendation thresholds
SUBMISSION_READY_SCORE = 80.0

MODEL = os.getenv("PI_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("PI_EFFORT", "high")

# Retrieval settings
CHUNK_CHARS = 450
CHUNK_OVERLAP = 80
TOP_K_RESPONSE = 4
TOP_K_KB = 3
ASSESSMENT_BATCH_SIZE = 8


def has_api_key() -> bool:
    """True if the Anthropic SDK is likely to find credentials: an env var, or a profile from `ant auth login`."""
    from pathlib import Path

    return bool(
        os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("ANTHROPIC_PROFILE")
        or (Path.home() / ".config" / "anthropic").exists()
    )
