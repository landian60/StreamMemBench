"""Abstract evidence-task construction interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.schemas.stream import StreamSegment


class EvidenceTaskBuilder(ABC):
    """Build v1 evidence anchors and task pairs from a stream segment."""

    @abstractmethod
    def build_evidence_anchors(self, segment: StreamSegment) -> list[EvidenceAnchor]:
        """Return source-supported evidence anchors with task pairs for the segment."""

    def revise_evidence_anchors(
        self,
        segment: StreamSegment,
        evidence_anchors: list[EvidenceAnchor],
        review: str,
    ) -> list[EvidenceAnchor]:
        """Return revised anchors, or an empty list to keep round-one anchors."""
        del segment, evidence_anchors, review
        return []
