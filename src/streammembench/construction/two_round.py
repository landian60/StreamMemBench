"""Two-round construction orchestration using the public benchmark schema."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from streammembench.construction.evidence_revision_reviewer import EvidenceRevisionReviewer
from streammembench.construction.evidence_task_builder import EvidenceTaskBuilder
from streammembench.schemas.evidence import BenchmarkItem
from streammembench.schemas.stream import StreamSegment


_NO_REVISION_SENTINELS = frozenset({
    "无需修改",
    "no changes needed",
    "no revision needed",
    "no revision is needed",
    "no changes are needed",
})


def _review_requires_revision(review: str) -> bool:
    normalized = review.strip().rstrip("。.!,！，,")
    return normalized.lower() not in _NO_REVISION_SENTINELS


def _stage_trace(owner: Any, attribute: str, anchors: list[Any]) -> dict[str, Any]:
    trace = getattr(owner, attribute, None)
    if isinstance(trace, dict):
        return trace
    return {
        "anchors": [anchor.to_dict() for anchor in anchors],
        "messages": [],
        "raw_response": "",
    }


def _review_trace(reviewer: Any, review: str) -> dict[str, str]:
    trace = getattr(reviewer, "review_trace", None)
    if isinstance(trace, dict) and trace:
        return trace
    return {"feedback": review, "raw_response": review}


@dataclass(frozen=True)
class ConstructionResult:
    item: BenchmarkItem | None
    log: dict[str, Any]


@dataclass
class TwoRoundConstructionPipeline:
    builder: EvidenceTaskBuilder
    reviewer: EvidenceRevisionReviewer

    def run_segment(self, segment: StreamSegment) -> ConstructionResult:
        for owner, attribute in (
            (self.builder, "round1_trace"),
            (self.builder, "round2_trace"),
            (self.reviewer, "review_trace"),
        ):
            if hasattr(owner, attribute):
                setattr(owner, attribute, {})
        round1 = self.builder.build_evidence_anchors(segment)
        review = self.reviewer.review(segment, round1) if round1 else "no changes needed"
        round2 = (
            self.builder.revise_evidence_anchors(segment, round1, review)
            if round1 and _review_requires_revision(review)
            else []
        )
        final = round2 or round1
        construction_round = "round2_revised" if round2 else "round1_unchanged"
        final = [
            replace(
                anchor,
                metadata={**anchor.metadata, "construction_round": construction_round},
            )
            for anchor in final
        ]
        item = None
        if final:
            item = BenchmarkItem(
                participant=str(segment.participant or ""),
                day=str(segment.day or ""),
                segment_id=int(segment.segment_id or 0),
                time_range=str(segment.time_range or ""),
                stream_segment=segment,
                evidence_anchors=final,
            )
        return ConstructionResult(
            item=item,
            log={
                "segment_id": segment.segment_id,
                "time_range": segment.time_range,
                "scene_full": str(segment.metadata.get("scene", "")),
                "num_raw_evidence": len(segment.observations),
                "round1": _stage_trace(self.builder, "round1_trace", round1),
                "review": _review_trace(self.reviewer, review),
                "round2": _stage_trace(self.builder, "round2_trace", round2),
                "final": [anchor.to_dict() for anchor in final],
                "final_evidence_ids": [anchor.evidence_id for anchor in final],
                "construction_round": construction_round,
            },
        )

    def run(
        self, segments: list[StreamSegment]
    ) -> tuple[list[BenchmarkItem], list[dict[str, Any]]]:
        items: list[BenchmarkItem] = []
        logs: list[dict[str, Any]] = []
        for segment in segments:
            result = self.run_segment(segment)
            logs.append(result.log)
            if result.item is not None:
                items.append(result.item)
        return items, logs
