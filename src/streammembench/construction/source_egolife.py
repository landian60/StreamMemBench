"""Convert upstream EgoLife text annotations into the public StreamSegment schema."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from streammembench.schemas.stream import Observation, StreamSegment
from streammembench.utils.io import write_json


def _time_to_seconds(value: str) -> float:
    match = re.match(r"(\d{2}):(\d{2}):(\d{2})(?:,(\d{3}))?$", value)
    if not match:
        raise ValueError(f"Cannot parse EgoLife timestamp: {value}")
    hour, minute, second, millis = match.groups()
    return int(hour) * 3600 + int(minute) * 60 + int(second) + int(millis or 0) / 1000


def _seconds_to_time(value: float) -> str:
    total = int(value)
    hour, remainder = divmod(total, 3600)
    minute, second = divmod(remainder, 60)
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def _base_hour(value: str) -> int:
    match = re.search(r"_(\d{2})(\d{2})(\d{2})(\d{2})(?:\.mp4)?$", value)
    if not match:
        raise ValueError(f"Cannot parse EgoLife hour segment: {value}")
    return int(match.group(1))


def _select_language(text: str, language: str) -> str:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if language == "cn":
        lines = [line for line in lines if re.search(r"[\u4e00-\u9fff]", line)]
    elif language == "en":
        lines = [line for line in lines if not re.search(r"[\u4e00-\u9fff]", line)]
    return "\n".join(lines)


def _clean_text(text: str, language: str) -> str:
    text = _select_language(text, language)
    return text.split("\n")[0].strip() if "\n" in text else text.strip()


def _normalized_source_key(value: str) -> tuple[str, str, str] | None:
    parts = value.replace(".mp4", "").split("/")
    if len(parts) != 3:
        return None
    participant, day, segment = parts
    if segment.startswith(f"{day}_") and not segment.startswith(participant):
        segment = segment[len(day) + 1 :]
    return participant, day, segment


def _load_timed_observations(
    path: Path,
    participant: str,
    day: str,
    *,
    source: str,
    language: str,
) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    observations: list[dict[str, Any]] = []
    for key, value in payload.items():
        identity = _normalized_source_key(key)
        if identity is None or identity[:2] != (participant, day):
            continue
        segment_name = identity[2]
        base_seconds = _base_hour(str(value.get("hour_segment", segment_name))) * 3600
        for entry in value.get("entries", []):
            text = str(entry.get("text", ""))
            text = _clean_text(text, language)
            if not text.strip():
                continue
            observations.append(
                {
                    "start_seconds": base_seconds + _time_to_seconds(str(entry["start"])),
                    "source": source,
                    "text": text.strip(),
                    "source_index": entry.get("index"),
                    "video_id": segment_name,
                }
            )
    return observations


def load_prepared_segment_day(
    path: str | Path,
    *,
    participant: str | None = None,
    day: str | None = None,
) -> list[StreamSegment]:
    """Load a prepared day in either source-v3 or public release segment format."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    participant = participant or payload.get("user") or payload.get("participant")
    day = day or payload.get("day")
    segments: list[StreamSegment] = []
    for raw_segment in payload.get("segments", []):
        stream_segment = raw_segment.get("stream_segment")
        if isinstance(stream_segment, dict):
            segment_payload = {
                **stream_segment,
                "participant": participant,
                "day": day,
                "segment_id": raw_segment.get("segment_id"),
                "time_range": raw_segment.get("time_range"),
                "metadata": {
                    **dict(stream_segment.get("metadata", {})),
                    **dict(raw_segment.get("metadata", {})),
                },
            }
            segment = StreamSegment.from_dict(segment_payload)
            is_placeholder = not segment.observations
            metadata = {
                **segment.metadata,
                "clip": segment.metadata.get("clip", f"{participant}/{day}".strip("/")),
                "num_events": int(
                    segment.metadata.get("num_events", len(segment.observations)) or 0
                ),
                "source": "streammembench_public_segments",
                "timeline_placeholder": bool(
                    segment.metadata.get("timeline_placeholder", is_placeholder)
                ),
                "has_video_content": bool(
                    segment.metadata.get("has_video_content", not is_placeholder)
                ),
            }
            segments.append(
                StreamSegment(
                    text=segment.text,
                    observations=segment.observations,
                    participant=str(participant or segment.participant or ""),
                    day=str(day or segment.day or ""),
                    segment_id=int(raw_segment.get("segment_id", segment.segment_id or 0)),
                    time_range=str(raw_segment.get("time_range", segment.time_range or "")),
                    metadata=metadata,
                )
            )
            continue

        raw_evidence = raw_segment.get("raw_evidence", []) or []
        observations = []
        for index, item in enumerate(raw_evidence):
            stream_index = item.get("stream_index", index)
            observations.append(
                Observation(
                    timestamp=f"stream_index:{stream_index}",
                    source=str(item.get("type", item.get("source", ""))),
                    text=str(item.get("text", "")),
                    metadata={"stream_index": stream_index},
                )
            )
        is_placeholder = not observations
        segments.append(
            StreamSegment(
                text="\n".join(item.text for item in observations),
                observations=observations,
                participant=str(participant or ""),
                day=str(day or ""),
                segment_id=int(raw_segment.get("segment_id", 0)),
                time_range=str(raw_segment.get("time_range", "")),
                metadata={
                    "clip": raw_segment.get("clip", f"{participant}/{day}".strip("/")),
                    "num_events": int(raw_segment.get("num_events", len(observations)) or 0),
                    "source": "egolife_prepared_segment_timeline",
                    "timeline_placeholder": is_placeholder,
                    "has_video_content": not is_placeholder,
                },
            )
        )
    return segments


def build_egolife_segments(
    *,
    dense_caption_path: str | Path,
    transcript_path: str | Path,
    participant: str,
    day: str,
    language: str = "cn",
    window_seconds: int = 300,
) -> list[StreamSegment]:
    """Build continuous fixed-window public stream segments from EgoLife text streams."""

    timed = _load_timed_observations(
        Path(dense_caption_path), participant, day, source="description", language=language
    )
    timed.extend(
        _load_timed_observations(
            Path(transcript_path), participant, day, source="dialog", language=language
        )
    )
    timed.sort(key=lambda item: (item["start_seconds"], item["source"], item["source_index"] or 0))
    for stream_index, item in enumerate(timed):
        item["stream_index"] = stream_index

    if not timed:
        return []
    first_start = int(timed[0]["start_seconds"] // window_seconds) * window_seconds
    last_start = int(timed[-1]["start_seconds"] // window_seconds) * window_seconds

    segments: list[StreamSegment] = []
    segment_id = 0
    for start in range(first_start, last_start + 1, window_seconds):
        end = start + window_seconds
        selected = [item for item in timed if start <= item["start_seconds"] < end]
        if not selected:
            continue
        observations = [
            Observation(
                timestamp=_seconds_to_time(item["start_seconds"]),
                source=item["source"],
                text=item["text"],
                metadata={
                    "stream_index": item["stream_index"],
                    "source_index": item["source_index"],
                    "video_id": item["video_id"],
                },
            )
            for item in selected
        ]
        segments.append(
            StreamSegment(
                text="\n".join(item.text for item in observations),
                observations=observations,
                participant=participant,
                day=day,
                segment_id=segment_id,
                time_range=f"{_seconds_to_time(start)} - {_seconds_to_time(end)}",
                metadata={
                    "source": "egolife_text_dense_transcript",
                    "language": language,
                    "window_seconds": window_seconds,
                    "has_video_content": True,
                },
            )
        )
        segment_id += 1
    return segments


def export_segment_day(segments: list[StreamSegment], path: str | Path) -> Path:
    participant = segments[0].participant if segments else ""
    day = segments[0].day if segments else ""
    return write_json(
        {
            "participant": participant,
            "day": day,
            "num_segments": len(segments),
            "segments": [
                {
                    "segment_id": segment.segment_id,
                    "time_range": segment.time_range,
                    "stream_segment": segment.to_dict(),
                    "metadata": segment.metadata,
                }
                for segment in segments
            ],
        },
        path,
    )
