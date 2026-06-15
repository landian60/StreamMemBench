"""Minimal runnable example for evaluating a complete agent."""

from __future__ import annotations

import json
from pathlib import Path

from streammembench.agents.adapter import AgentAdapter
from streammembench.evaluation.runner import EvaluationRunner
from streammembench.memory.base import Interaction
from streammembench.schemas.evidence import BenchmarkItem
from streammembench.schemas.stream import StreamSegment
from streammembench.utils.io import read_json


class ExampleAgent:
    """Small agent backend that demonstrates the integration contract."""

    def __init__(self) -> None:
        self.records: list[str] = []

    def observe(self, segment: StreamSegment) -> None:
        self.records.append(segment.text)

    def act(self, messages: list[dict[str, str]]) -> str:
        del messages
        return self.records[-1] if self.records else ""

    def remember(self, interaction: Interaction) -> None:
        self.records.append(interaction.revised_answer or interaction.answer)

    def reset(self) -> None:
        self.records.clear()

    def retrieve(self, query: str, top_k: int) -> list[dict[str, str]]:
        del query
        return [{"text": record, "source": "example_agent"} for record in self.records[-top_k:]]

    def inspect_memory_records(self) -> list[dict[str, str]]:
        return [{"text": record, "source": "example_agent"} for record in self.records]


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    payload = read_json(root / "data/samples/mini_stream.json")
    item = BenchmarkItem.from_dict(payload["items"][0])
    system = AgentAdapter(run_id="agent-example", agent=ExampleAgent())
    result = EvaluationRunner(system).run_item(item)[0]
    print(
        json.dumps(
            {
                "system_name": result.system_name,
                "evidence_id": result.evidence_id,
                "fidelity": result.fidelity,
                "initial_evidence_use": result.initial_evidence_use,
                "feedback_incorporation": result.feedback_incorporation,
                "followup_reuse": result.followup_reuse,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
