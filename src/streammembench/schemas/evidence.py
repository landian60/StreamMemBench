"""Schemas for evidence anchors and benchmark items."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from streammembench.schemas.stream import StreamSegment
from streammembench.schemas.task import EvidenceTaskPair


@dataclass(frozen=True)
class SupportingObservation:
    timestamp: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SupportingObservation:
        return cls(
            timestamp=str(payload.get("timestamp", "")),
            source=str(payload.get("source", "")),
            text=str(payload.get("text", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {"timestamp": self.timestamp, "source": self.source, "text": self.text}
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(frozen=True)
class SourceSpan:
    time_window: str
    clip: str
    raw_indices: list[int | str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SourceSpan:
        return cls(
            time_window=str(payload.get("time_window", "")),
            clip=str(payload.get("clip", "")),
            raw_indices=list(payload.get("raw_indices", [])),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "time_window": self.time_window,
            "clip": self.clip,
            "raw_indices": self.raw_indices,
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(frozen=True)
class EvidenceAnchor:
    evidence_id: str
    evidence_statement: str
    evidence_type: str
    subject: str
    supporting_observations: list[SupportingObservation]
    source_span: SourceSpan
    tasks: EvidenceTaskPair
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceAnchor:
        return cls(
            evidence_id=str(payload.get("evidence_id", "")),
            evidence_statement=str(payload.get("evidence_statement", "")),
            evidence_type=str(payload.get("evidence_type", "")),
            subject=str(payload.get("subject", "")),
            supporting_observations=[
                SupportingObservation.from_dict(item)
                for item in payload.get("supporting_observations", [])
            ],
            source_span=SourceSpan.from_dict(payload.get("source_span", {})),
            tasks=EvidenceTaskPair.from_dict(payload.get("tasks", {})),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "evidence_id": self.evidence_id,
            "evidence_statement": self.evidence_statement,
            "evidence_type": self.evidence_type,
            "subject": self.subject,
            "supporting_observations": [
                item.to_dict() for item in self.supporting_observations
            ],
            "source_span": self.source_span.to_dict(),
            "tasks": self.tasks.to_dict(),
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(frozen=True)
class BenchmarkItem:
    participant: str
    day: str
    segment_id: int
    time_range: str
    stream_segment: StreamSegment
    evidence_anchors: list[EvidenceAnchor]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchmarkItem:
        stream_payload = dict(payload.get("stream_segment", {}))
        stream_payload.setdefault("participant", payload.get("participant"))
        stream_payload.setdefault("day", payload.get("day"))
        stream_payload.setdefault("segment_id", payload.get("segment_id"))
        stream_payload.setdefault("time_range", payload.get("time_range"))
        return cls(
            participant=str(payload.get("participant", "")),
            day=str(payload.get("day", "")),
            segment_id=int(payload.get("segment_id", 0)),
            time_range=str(payload.get("time_range", "")),
            stream_segment=StreamSegment.from_dict(stream_payload),
            evidence_anchors=[
                EvidenceAnchor.from_dict(item) for item in payload.get("evidence_anchors", [])
            ],
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "participant": self.participant,
            "day": self.day,
            "segment_id": self.segment_id,
            "time_range": self.time_range,
            "stream_segment": self.stream_segment.to_dict(),
            "evidence_anchors": [item.to_dict() for item in self.evidence_anchors],
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data
