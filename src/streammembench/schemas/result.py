"""Schemas for evaluation outputs and metric summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationResult:
    run_id: str
    system_name: str
    participant: str
    day: str
    evidence_id: str
    fidelity: float
    initial_evidence_use: float
    feedback_incorporation: float
    followup_reuse: float
    initial_answer: str = ""
    feedback: str = ""
    revised_answer: str = ""
    followup_answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvaluationResult:
        return cls(
            run_id=str(payload.get("run_id", "")),
            system_name=str(payload.get("system_name", "")),
            participant=str(payload.get("participant", "")),
            day=str(payload.get("day", "")),
            evidence_id=str(payload.get("evidence_id", "")),
            fidelity=float(payload.get("fidelity", 0.0)),
            initial_evidence_use=float(payload.get("initial_evidence_use", 0.0)),
            feedback_incorporation=float(payload.get("feedback_incorporation", 0.0)),
            followup_reuse=float(payload.get("followup_reuse", 0.0)),
            initial_answer=str(payload.get("initial_answer", "")),
            feedback=str(payload.get("feedback", "")),
            revised_answer=str(payload.get("revised_answer", "")),
            followup_answer=str(payload.get("followup_answer", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "run_id": self.run_id,
            "system_name": self.system_name,
            "participant": self.participant,
            "day": self.day,
            "evidence_id": self.evidence_id,
            "fidelity": self.fidelity,
            "initial_evidence_use": self.initial_evidence_use,
            "feedback_incorporation": self.feedback_incorporation,
            "followup_reuse": self.followup_reuse,
            "initial_answer": self.initial_answer,
            "feedback": self.feedback,
            "revised_answer": self.revised_answer,
            "followup_answer": self.followup_answer,
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(frozen=True)
class MetricSummary:
    count: int
    fidelity: float
    initial_evidence_use: float
    feedback_incorporation: float
    followup_reuse: float
    feedback_incorporation_applicable_count: int = 0

    @classmethod
    def empty(cls) -> MetricSummary:
        return cls(
            count=0,
            fidelity=0.0,
            initial_evidence_use=0.0,
            feedback_incorporation=0.0,
            followup_reuse=0.0,
            feedback_incorporation_applicable_count=0,
        )

    @classmethod
    def from_results(cls, results: list[EvaluationResult]) -> MetricSummary:
        if not results:
            return cls.empty()

        def mean(key: str) -> float:
            return sum(float(getattr(item, key)) for item in results) / len(results)

        feedback_applicable = [
            item
            for item in results
            if bool(item.metadata.get("feedback_incorporation_applicable"))
        ]
        feedback_incorporation = (
            sum(float(item.feedback_incorporation) for item in feedback_applicable)
            / len(feedback_applicable)
            if feedback_applicable
            else 0.0
        )
        return cls(
            count=len(results),
            fidelity=mean("fidelity"),
            initial_evidence_use=mean("initial_evidence_use"),
            feedback_incorporation=feedback_incorporation,
            followup_reuse=mean("followup_reuse"),
            feedback_incorporation_applicable_count=len(feedback_applicable),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "fidelity": self.fidelity,
            "initial_evidence_use": self.initial_evidence_use,
            "feedback_incorporation": self.feedback_incorporation,
            "feedback_incorporation_applicable_count": (
                self.feedback_incorporation_applicable_count
            ),
            "followup_reuse": self.followup_reuse,
        }
