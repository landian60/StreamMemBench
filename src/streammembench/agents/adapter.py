"""Bridge a complete agent into the StreamMemBench memory-system contract."""

from __future__ import annotations

from typing import Any, Protocol

from streammembench.memory.base import Interaction, MemorySystem
from streammembench.schemas.stream import StreamSegment


class AgentBackend(Protocol):
    """Minimal interface implemented by an agent integration."""

    def observe(self, segment: StreamSegment) -> None:
        """Receive one chronological stream segment."""

    def act(self, messages: list[dict[str, str]]) -> str:
        """Produce an assistant response from the agent's current state."""

    def remember(self, interaction: Interaction) -> None:
        """Persist an evaluated interaction in the agent's memory."""

    def reset(self) -> None:
        """Clear agent state before a new benchmark run."""


class AgentAdapter(MemorySystem):
    """Expose an agent backend through the benchmark evaluation interface."""

    system_name = "agent"

    def __init__(
        self,
        run_id: str,
        agent: AgentBackend,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(run_id=run_id, config=config)
        self.agent = agent

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        if isinstance(segment, dict):
            segment = StreamSegment.from_dict(segment)
        self.agent.observe(segment)

    def generate_response(self, user_request: str) -> str:
        return self.agent.act([{"role": "user", "content": user_request}])

    def generate_response_with_feedback(
        self,
        user_request: str,
        feedback: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        messages = list(history or [{"role": "user", "content": user_request}])
        messages.append({"role": "user", "content": feedback})
        return self.agent.act(messages)

    def store_interaction(self, interaction: Interaction | dict[str, Any]) -> None:
        if isinstance(interaction, dict):
            interaction = Interaction(
                user_request=str(interaction.get("user_request", "")),
                answer=str(interaction.get("answer", "")),
                feedback=interaction.get("feedback"),
                revised_answer=interaction.get("revised_answer"),
                metadata=dict(interaction.get("metadata", {})),
            )
        self.agent.remember(interaction)

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        retrieve = getattr(self.agent, "retrieve", None)
        return list(retrieve(query, top_k)) if callable(retrieve) else []

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        inspect = getattr(self.agent, "inspect_memory_records", None)
        return list(inspect()) if callable(inspect) else []

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = getattr(self.agent, "diagnostics", None)
        return dict(diagnostics()) if callable(diagnostics) else {}

    def reset_memories(self) -> None:
        self.agent.reset()
