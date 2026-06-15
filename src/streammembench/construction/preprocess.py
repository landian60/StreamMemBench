"""Preprocessing helpers for raw stream segments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from streammembench.schemas.stream import StreamSegment
from streammembench.utils.io import read_json
from streammembench.utils.text import normalize_space


def normalize_stream_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    normalized["text"] = normalize_space(str(normalized.get("text", "")))
    normalized["observations"] = [
        {
            **dict(item),
            "text": normalize_space(str(item.get("text", ""))),
        }
        for item in normalized.get("observations", [])
    ]
    return normalized


def load_stream_segment(path: str | Path) -> StreamSegment:
    payload = read_json(path)
    if "stream_segment" in payload:
        payload = payload["stream_segment"]
    return StreamSegment.from_dict(normalize_stream_payload(payload))


def load_stream_segments(path: str | Path) -> list[StreamSegment]:
    payload = read_json(path)
    if "segments" not in payload:
        return [load_stream_segment(path)]

    segments: list[StreamSegment] = []
    for segment in payload.get("segments", []):
        stream_payload = dict(segment.get("stream_segment", {}))
        stream_payload.setdefault("participant", payload.get("participant"))
        stream_payload.setdefault("day", payload.get("day"))
        stream_payload.setdefault("segment_id", segment.get("segment_id"))
        stream_payload.setdefault("time_range", segment.get("time_range"))
        segments.append(StreamSegment.from_dict(normalize_stream_payload(stream_payload)))
    return segments
