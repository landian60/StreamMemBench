"""Schemas for stream segments and observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Observation:
    timestamp: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Observation:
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
class StreamSegment:
    text: str
    observations: list[Observation] = field(default_factory=list)
    participant: str | None = None
    day: str | None = None
    segment_id: int | None = None
    time_range: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StreamSegment:
        return cls(
            text=str(payload.get("text", "")),
            observations=[
                Observation.from_dict(item) for item in payload.get("observations", [])
            ],
            participant=payload.get("participant"),
            day=payload.get("day"),
            segment_id=payload.get("segment_id"),
            time_range=payload.get("time_range"),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "text": self.text,
            "observations": [item.to_dict() for item in self.observations],
        }
        if self.participant is not None:
            data["participant"] = self.participant
        if self.day is not None:
            data["day"] = self.day
        if self.segment_id is not None:
            data["segment_id"] = self.segment_id
        if self.time_range is not None:
            data["time_range"] = self.time_range
        if self.metadata:
            data["metadata"] = self.metadata
        return data
