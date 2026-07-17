"""Base memory-system contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from streammembench.memory.capabilities import MemorySystemCapabilities
from streammembench.schemas.stream import StreamSegment


@dataclass(frozen=True)
class Interaction:
    user_request: str
    answer: str
    feedback: str | None = None
    revised_answer: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class MemorySystem(ABC):
    """Agent-like memory-system contract used by StreamMemBench evaluation."""

    system_name = "base"
    supports_saved_record_inspection = False
    supports_usage_metrics = False
    supports_exact_resume = False

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        self.run_id = run_id
        self.config = config or {}

    @classmethod
    def create(
        cls,
        run_id: str,
        config: dict[str, Any] | None = None,
    ) -> MemorySystem:
        return cls(run_id=run_id, config=config)

    @property
    def name(self) -> str:
        return self.system_name

    @property
    def lang(self) -> str:
        return str(self.config.get("language", "zh"))

    @property
    def retrieval_top_k(self) -> int:
        """Return the configured answer-time retrieval budget."""
        retrieval = self.config.get("retrieval", {})
        if not isinstance(retrieval, dict):
            return 10
        return max(1, int(retrieval.get("top_k", 10)))

    @abstractmethod
    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        """Add one first-person stream segment to the memory system."""

    @abstractmethod
    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Retrieve memory records relevant to a query, when supported."""

    @abstractmethod
    def generate_response(self, user_request: str) -> str:
        """Answer a user task from the memory system state."""

    @abstractmethod
    def generate_response_with_feedback(
        self,
        user_request: str,
        feedback: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Answer again after user feedback has been provided."""

    @abstractmethod
    def store_interaction(self, interaction: Interaction | dict[str, Any]) -> None:
        """Store an evaluated interaction trace without benchmark-only labels."""

    @abstractmethod
    def reset_memories(self) -> None:
        """Clear memory state for a new run."""

    def save_memories(self) -> None:
        """Persist memory state if the system supports explicit saves."""
        return None

    def load_memories(self) -> None:
        """Load memory state if the system supports explicit loads."""
        return None

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        """Return saved semantic memory records for fidelity auditing when supported."""
        return []

    def diagnostics(self) -> dict[str, Any]:
        """Return implementation-neutral efficiency and issue diagnostics."""
        return {}

    def capabilities(self) -> MemorySystemCapabilities:
        """Return adapter capabilities used by formal evaluation orchestration."""
        return MemorySystemCapabilities(
            saved_record_inspection=self.supports_saved_record_inspection,
            usage_metrics=self.supports_usage_metrics,
            exact_resume=self.supports_exact_resume,
        )

    # Backward-compatible aliases for older StreamMemBench names.
    def ingest_stream_segment(self, segment: StreamSegment | dict[str, Any]) -> None:
        self.add_stream_to_memory(segment)

    def retrieve_evidence(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        return self.retrieve_memory(query=query, top_k=top_k)

    def answer_task(self, user_request: str) -> str:
        return self.generate_response(user_request)

    def answer_with_feedback(self, user_request: str, answer: str, feedback: str) -> str:
        return self.generate_response_with_feedback(
            user_request,
            feedback,
            history=[
                {"role": "user", "content": user_request},
                {"role": "assistant", "content": answer},
            ],
        )

    def reset(self) -> None:
        self.reset_memories()


class MemorySystemUnavailableError(RuntimeError):
    """Raised when an optional memory-system is not ready to run."""
