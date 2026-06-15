"""Raw-record RAG baseline adapted from the original `ai` target."""

from __future__ import annotations

from typing import Any

from streammembench.memory.base import Interaction
from streammembench.memory.baselines.rag_extracted import (
    IndexedEvidence,
    _BaseRagSystem,
    _interaction_text,
)
from streammembench.utils.text import normalize_space


class RagRawSystem(_BaseRagSystem):
    system_name = "rag_raw"

    def _extract_records(
        self,
        content: str,
        metadata: dict[str, Any],
    ) -> list[IndexedEvidence]:
        return [
            IndexedEvidence(
                text=normalize_space(content),
                source=str(metadata.get("record_type", "memory")),
                day=str(metadata.get("day", "")),
                segment_id=metadata.get("segment_id"),
                metadata=metadata,
            )
        ]

    def store_interaction(self, interaction: Interaction | dict[str, Any]) -> None:
        if isinstance(interaction, dict):
            interaction = Interaction(
                user_request=str(interaction.get("user_request", "")),
                answer=str(interaction.get("answer", "")),
                feedback=interaction.get("feedback"),
                revised_answer=interaction.get("revised_answer"),
                metadata=dict(interaction.get("metadata", {})),
            )
        self._interactions.append(interaction)
        self._records.append(
            IndexedEvidence(
                text=normalize_space(_interaction_text(interaction, self._last_person, lang=self.lang)),
                source="assistant_interaction",
                metadata={
                    "record_type": "assistant_interaction",
                    "record_person": self._last_person,
                },
            )
        )

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        results = super().retrieve_memory(query=query, top_k=top_k)
        for result in results:
            result["extraction_mode"] = "raw_record"
        return results
