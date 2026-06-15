"""Metric helpers for deterministic local evaluation."""

from __future__ import annotations

from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.utils.text import token_overlap_score

METRIC_NAMES = (
    "fidelity",
    "initial_evidence_use",
    "feedback_incorporation",
    "followup_reuse",
)


def normalize_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def evidence_use_score(answer: str, evidence_anchor: EvidenceAnchor) -> float:
    return normalize_score(token_overlap_score(evidence_anchor.evidence_statement, answer))


def expected_behavior_score(answer: str, expected_behavior: str) -> float:
    return normalize_score(token_overlap_score(expected_behavior, answer))


def feedback_incorporation_score(revised_answer: str, feedback: str) -> float:
    if not feedback.strip():
        return 0.0
    return normalize_score(token_overlap_score(feedback, revised_answer))


def bounded_mean(*values: float) -> float:
    filtered = [normalize_score(value) for value in values]
    if not filtered:
        return 0.0
    return sum(filtered) / len(filtered)
