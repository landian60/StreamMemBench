"""Construction pipeline scaffolding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from streammembench.config import StreamMemBenchConfig
from streammembench.construction.preprocess import load_stream_segments
from streammembench.schemas.evidence import BenchmarkItem, EvidenceAnchor
from streammembench.schemas.stream import StreamSegment


@dataclass
class BuildPipeline:
    dataset_root: Path
    segment_glob: str = "segments/**/*.json"
    evidence_task_glob: str = "evidence_tasks/**/*.json"
    output_dir: Path | None = None

    @classmethod
    def from_config(cls, config: StreamMemBenchConfig) -> BuildPipeline:
        return cls(
            dataset_root=config.resolve_path("dataset.root", "data/streammembench_v1"),
            segment_glob=str(config.get("dataset.segment_glob", "segments/**/*.json")),
            evidence_task_glob=str(
                config.get("dataset.evidence_task_glob", "evidence_tasks/**/*.json")
            ),
            output_dir=(
                config.resolve_path("build.output_dir")
                if config.get("build.output_dir") is not None
                else None
            ),
        )

    def segment_paths(self) -> list[Path]:
        return sorted(self.dataset_root.glob(self.segment_glob))

    def evidence_task_paths(self) -> list[Path]:
        return sorted(self.dataset_root.glob(self.evidence_task_glob))

    def load_segments(self) -> list[StreamSegment]:
        segments: list[StreamSegment] = []
        for path in self.segment_paths():
            segments.extend(load_stream_segments(path))
        return segments

    def build_item(
        self,
        participant: str,
        day: str,
        segment_id: int,
        time_range: str,
        segment: StreamSegment,
        evidence_anchors: list[EvidenceAnchor],
    ) -> BenchmarkItem:
        return BenchmarkItem(
            participant=participant,
            day=day,
            segment_id=segment_id,
            time_range=time_range,
            stream_segment=segment,
            evidence_anchors=evidence_anchors,
        )
