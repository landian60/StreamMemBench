"""Abstract reviewer for round-two evidence-task revision."""

from __future__ import annotations

from abc import ABC, abstractmethod

from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.schemas.stream import StreamSegment


class EvidenceRevisionReviewer(ABC):
    """Give revision feedback for evidence anchors before the next construction round."""

    @abstractmethod
    def review(self, segment: StreamSegment, evidence_anchors: list[EvidenceAnchor]) -> str:
        """Return natural-language revision feedback for the candidate anchors."""
