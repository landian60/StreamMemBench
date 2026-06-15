"""Export helpers for constructed benchmark artifacts."""

from __future__ import annotations

from pathlib import Path

from streammembench.schemas.evidence import BenchmarkItem
from streammembench.utils.io import write_json, write_jsonl


def export_benchmark_items(items: list[BenchmarkItem], path: str | Path) -> Path:
    return write_json({"items": [item.to_dict() for item in items]}, path)


def export_benchmark_items_jsonl(items: list[BenchmarkItem], path: str | Path) -> Path:
    return write_jsonl((item.to_dict() for item in items), path)


def export_benchmark_day(items: list[BenchmarkItem], path: str | Path) -> Path:
    participant = items[0].participant if items else ""
    day = items[0].day if items else ""
    return write_json(
        {
            "participant": participant,
            "day": day,
            "num_items": len(items),
            "num_evidence_anchors": sum(len(item.evidence_anchors) for item in items),
            "items": [item.to_dict() for item in items],
        },
        path,
    )


def export_construction_logs(
    logs: list[dict],
    path: str | Path,
    *,
    participant: str = "",
    day: str = "",
) -> Path:
    return write_json(
        {
            "day": day,
            "num_segments": len(logs),
            "participant": participant,
            "round1_total": sum(
                len(log.get("round1", {}).get("anchors", [])) for log in logs
            ),
            "round2_total": sum(len(log.get("final", [])) for log in logs),
            "segments": logs,
        },
        path,
    )
