"""Schemas for evidence-anchored task pairs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskSpec:
    user_request: str
    expected_behavior: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TaskSpec:
        return cls(
            user_request=str(payload.get("user_request", "")),
            expected_behavior=str(payload.get("expected_behavior", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "user_request": self.user_request,
            "expected_behavior": self.expected_behavior,
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(frozen=True)
class InitialTask(TaskSpec):
    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> InitialTask:
        spec = TaskSpec.from_dict(payload)
        return cls(
            user_request=spec.user_request,
            expected_behavior=spec.expected_behavior,
            metadata=spec.metadata,
        )


@dataclass(frozen=True)
class FollowupTask(TaskSpec):
    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FollowupTask:
        spec = TaskSpec.from_dict(payload)
        return cls(
            user_request=spec.user_request,
            expected_behavior=spec.expected_behavior,
            metadata=spec.metadata,
        )


@dataclass(frozen=True)
class EvidenceTaskPair:
    initial_task: InitialTask
    followup_task: FollowupTask
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceTaskPair:
        return cls(
            initial_task=InitialTask.from_dict(payload.get("initial_task", {})),
            followup_task=FollowupTask.from_dict(payload.get("followup_task", {})),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "initial_task": self.initial_task.to_dict(),
            "followup_task": self.followup_task.to_dict(),
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data
