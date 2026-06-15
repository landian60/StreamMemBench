"""LLM-backed two-round construction stages using the public schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from streammembench.construction.evidence_revision_reviewer import EvidenceRevisionReviewer
from streammembench.construction.evidence_task_builder import EvidenceTaskBuilder
from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.schemas.stream import StreamSegment
from streammembench.utils.llm import OpenAICompatibleLLM, extract_json, prompt_sections


def _ego_name(participant: str | None) -> str:
    raw = str(participant or "User")
    return raw.split("_", 1)[-1].capitalize()


def _observations_text(segment: StreamSegment) -> str:
    return "\n".join(
        f"[{item.metadata.get('stream_index', index)}] [{item.source}] {item.text}"
        for index, item in enumerate(segment.observations)
    )


_REVISE_PROMPT = {
    "zh": (
        "请根据下面的审核意见修改候选 Evidence Anchors，并仍按原公开 schema "
        "输出完整列表。无需修改的条目原样保留。\n\n{review}"
    ),
    "en": (
        "Revise the candidate Evidence Anchors based on the review feedback below. "
        "Output the full list using the original public schema. "
        "Keep entries that need no revision as-is.\n\n{review}"
    ),
}


class LLMEvidenceTaskBuilder(EvidenceTaskBuilder):
    def __init__(self, config: dict[str, Any], prompt_path: str | Path) -> None:
        self.llm = OpenAICompatibleLLM(config)
        self.system_prompt, self.user_template = prompt_sections(prompt_path)
        self.lang = str(config.get("language", "zh"))
        self.round1_trace: dict[str, Any] = {}
        self.round2_trace: dict[str, Any] = {}

    def _messages(self, segment: StreamSegment) -> list[dict[str, str]]:
        clip = f"{segment.participant or ''}/{segment.day or ''}".strip("/")
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": self.user_template.format(
                    participant=segment.participant or "",
                    day=segment.day or "",
                    segment_id=segment.segment_id,
                    time_range=segment.time_range or "",
                    clip=clip,
                    ego_name=_ego_name(segment.participant),
                    stream_segment_text=segment.text,
                    observations_text=_observations_text(segment),
                ),
            },
        ]

    def _parse(self, raw: str) -> list[EvidenceAnchor]:
        payload = extract_json(raw)
        raw_anchors = payload.get("evidence_anchors", []) if isinstance(payload, dict) else payload
        if not isinstance(raw_anchors, list):
            raise ValueError("Construction response evidence_anchors must be a list.")
        return [EvidenceAnchor.from_dict(item) for item in raw_anchors]

    def build_evidence_anchors(self, segment: StreamSegment) -> list[EvidenceAnchor]:
        messages = self._messages(segment)
        raw = self.llm.complete(messages, temperature=0.3)
        anchors = self._parse(raw)
        self.round1_trace = {
            "anchors": [anchor.to_dict() for anchor in anchors],
            "messages": messages,
            "raw_response": raw,
        }
        return anchors

    def revise_evidence_anchors(
        self,
        segment: StreamSegment,
        evidence_anchors: list[EvidenceAnchor],
        review: str,
    ) -> list[EvidenceAnchor]:
        messages = self._messages(segment)
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"evidence_anchors": [item.to_dict() for item in evidence_anchors]},
                    ensure_ascii=False,
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": _REVISE_PROMPT.get(self.lang, _REVISE_PROMPT["en"]).format(
                    review=review
                ),
            }
        )
        raw = self.llm.complete(messages, temperature=0.2)
        anchors = self._parse(raw)
        self.round2_trace = {
            "anchors": [anchor.to_dict() for anchor in anchors],
            "messages": messages,
            "raw_response": raw,
        }
        return anchors


class LLMEvidenceRevisionReviewer(EvidenceRevisionReviewer):
    def __init__(self, config: dict[str, Any], prompt_path: str | Path) -> None:
        self.llm = OpenAICompatibleLLM(config)
        self.system_prompt, self.user_template = prompt_sections(prompt_path)
        self.review_trace: dict[str, Any] = {}

    def review(self, segment: StreamSegment, evidence_anchors: list[EvidenceAnchor]) -> str:
        raw_evidence = _observations_text(segment)
        anchor_text = json.dumps(
            [anchor.to_dict() for anchor in evidence_anchors], ensure_ascii=False, indent=2
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": self.user_template.format(
                    evidence_text=raw_evidence,
                    anchor_text=anchor_text,
                ),
            },
        ]
        raw = self.llm.complete(
            messages,
            temperature=0.1,
        )
        self.review_trace = {"feedback": raw, "raw_response": raw}
        return raw
