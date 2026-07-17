"""Extraction-style RAG memory baseline.

This mirrors the source research pipeline's extracted-memory RAG target:
stream records are converted to first-person context records, optional LLM
extraction turns them into compact memories, retrieval ranks memories, and
evaluated interactions are written back as assistant-interaction records.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from streammembench.memory.base import Interaction, MemorySystem
from streammembench.schemas.stream import StreamSegment
from streammembench.utils.text import normalize_space, token_overlap_score

_RAG_MEMORY_EXTRACTION_PROMPTS = {
    "zh": (
        "你是记忆提取模块。你的任务是从输入记录中提取后续个人助理可能需要复用的记忆。"
        "只根据输入中明确出现的信息提取，不要补全、猜测或泛化。"
        "合并同一互动主题下的相邻细节，避免逐句记录。"
        "保留对后续任务有帮助的事实、约束、偏好、承诺、纠错反馈、物品、地点、人物关系和结果。"
        "忽略低价值寒暄、纯格式说明和无法复用的临时措辞。"
        "输出必须是严格 JSON 对象，且只包含 memories 字段。"
        "memories 是数组，每项包含 memory、category、participants、keywords。"
    ),
    "en": (
        "You are a memory extraction module. Your task is to extract memories from input "
        "records that a personal assistant may need to reuse later. "
        "Extract only from information explicitly present in the input; do not supplement, "
        "guess, or generalize. "
        "Merge adjacent details under the same interaction topic; avoid sentence-by-sentence logging. "
        "Preserve facts, constraints, preferences, commitments, corrections, items, locations, "
        "relationships, and outcomes useful for future tasks. "
        "Ignore low-value pleasantries, formatting instructions, and non-reusable phrasing. "
        "Output must be a strict JSON object containing only a 'memories' field. "
        "'memories' is an array, each item containing memory, category, participants, and keywords."
    ),
}


def _extraction_system_prompt(lang: str) -> str:
    return _RAG_MEMORY_EXTRACTION_PROMPTS.get(lang, _RAG_MEMORY_EXTRACTION_PROMPTS["en"])


@dataclass(frozen=True)
class IndexedEvidence:
    text: str
    source: str
    participant: str | None = None
    day: str | None = None
    segment_id: int | None = None
    timestamp: str | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self, score: float) -> dict[str, Any]:
        data: dict[str, Any] = {"text": self.text, "source": self.source, "score": score}
        if self.participant is not None:
            data["participant"] = self.participant
        if self.day is not None:
            data["day"] = self.day
        if self.segment_id is not None:
            data["segment_id"] = self.segment_id
        if self.timestamp is not None:
            data["timestamp"] = self.timestamp
        if self.metadata:
            data["metadata"] = self.metadata
        return data


def _record_person(participant: str | None) -> str:
    raw = str(participant or "User")
    parts = raw.split("_", 1)
    return parts[1].capitalize() if len(parts) > 1 else raw


_STREAM_LABELS = {
    "zh": {
        "recorder": "记录人",
        "date": "日期",
        "time_window": "时间窗口",
        "video_clip": "视频片段",
        "first_person": "第一视角情景记录",
    },
    "en": {
        "recorder": "Recorder",
        "date": "Date",
        "time_window": "Time Window",
        "video_clip": "Video Clip",
        "first_person": "First-Person Context Record",
    },
}


def _stream_record_text(stream_segment: StreamSegment, lang: str = "zh") -> str:
    labels = _STREAM_LABELS.get(lang, _STREAM_LABELS["en"])
    person = _record_person(stream_segment.participant)
    lines = []
    for index, observation in enumerate(stream_segment.observations):
        stream_index = observation.metadata.get("stream_index", index)
        lines.append(f"[{stream_index}][{observation.source}] {observation.text}")
    if not lines:
        lines = [line.strip() for line in stream_segment.text.splitlines() if line.strip()]
    return "\n".join(
        [
            f"{labels['recorder']}: {person}",
            f"{labels['date']}: {stream_segment.day or ''}",
            f"{labels['time_window']}: {stream_segment.time_range or ''}",
            f"{labels['video_clip']}: {stream_segment.participant or ''}/{stream_segment.day or ''}",
            f"{labels['first_person']}:",
            *lines,
        ]
    )


_INTERACTION_LABELS = {
    "zh": {
        "user_says": "{name} 对 AI 说",
        "ai_answer": "AI 回答",
        "feedback": "{name} 反馈",
        "revised": "AI 改进回答",
    },
    "en": {
        "user_says": "{name} says to AI",
        "ai_answer": "AI Answer",
        "feedback": "{name} Feedback",
        "revised": "AI Revised Answer",
    },
}


def _interaction_text(interaction: Interaction, ego_name: str = "User", lang: str = "zh") -> str:
    labels = _INTERACTION_LABELS.get(lang, _INTERACTION_LABELS["en"])
    parts = [
        f"{labels['user_says'].format(name=ego_name)}:\n{interaction.user_request}",
        f"{labels['ai_answer']}:\n{interaction.answer}",
    ]
    if interaction.feedback:
        parts.append(f"{labels['feedback'].format(name=ego_name)}:\n{interaction.feedback}")
    if interaction.revised_answer:
        parts.append(f"{labels['revised']}:\n{interaction.revised_answer}")
    return "\n\n".join(parts)


_STR = {
    "zh": {
        "no_memory": "我没有检索到足够的记忆来回答这个问题。",
        "gen_system_prompt": (
            "你是 {person} 的个人 AI 助手。"
            "请根据检索到的记忆回答用户的问题。只能使用提供的信息，不要编造；"
            "如果信息不足，直接说你不清楚。用自然口语回答。"
        ),
        "gen_user_prompt": "相关记忆：\n{snippets}\n\n用户问题：{user_request}",
        "retrieved_memories": "我检索到的相关记忆是：\n{snippets}",
        "related_feedback": "相关反馈：{feedback}",
        "feedback_system_prompt": (
            "你是 {person} 的个人 AI 助手。用户对你的上一个回答给出了反馈，"
            "请根据反馈和检索到的记忆改进你的回答。只能使用提供的信息，不要编造。"
        ),
        "please_reanswer": "请重新回答。",
        "feedback_fallback": "{answer}\n相关反馈：{feedback}",
    },
    "en": {
        "no_memory": "I don't have enough memories to answer this question.",
        "gen_system_prompt": (
            "You are {person}'s personal AI assistant. "
            "Answer the user's question based on the retrieved memories. "
            "Only use the provided information; do not fabricate. "
            "If the information is insufficient, say you don't know. "
            "Answer in natural conversational language."
        ),
        "gen_user_prompt": "Relevant memories:\n{snippets}\n\nUser question: {user_request}",
        "retrieved_memories": "The relevant memories I retrieved are:\n{snippets}",
        "related_feedback": "Related feedback: {feedback}",
        "feedback_system_prompt": (
            "You are {person}'s personal AI assistant. The user gave feedback "
            "on your previous answer. Improve your answer based on the feedback "
            "and retrieved memories. Only use the provided information; "
            "do not fabricate."
        ),
        "please_reanswer": "Please answer again.",
        "feedback_fallback": "{answer}\nRelated feedback: {feedback}",
    },
}


def _parse_memories_json(text: str) -> list[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return []
    candidates = [raw]
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part:
                candidates.append(part)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("memories"), list):
            return [item for item in parsed["memories"] if isinstance(item, dict)]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def _llm_settings(config: dict[str, Any], section: str) -> dict[str, Any]:
    settings = dict(config.get("memory_systems", {}).get(section, {}))
    llm = dict(settings.get("llm", {}))
    return {
        "api_key": llm.get("api_key")
        or os.environ.get("MEMORY_LLM_API_KEY")
        or os.environ.get("LLM_MEMORY_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
        "base_url": llm.get("base_url")
        or os.environ.get("MEMORY_LLM_BASE_URL")
        or os.environ.get("LLM_MEMORY_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.deepseek.com",
        "model": llm.get("model")
        or os.environ.get("MEMORY_LLM_MODEL")
        or os.environ.get("LLM_MEMORY_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or "deepseek-v4-pro",
        "max_tokens": int(llm.get("max_tokens", 2048) or 2048),
    }


def _call_llm(
    messages: list[dict[str, str]],
    *,
    config: dict[str, Any],
    section: str,
    temperature: float = 0.2,
) -> str | None:
    settings = _llm_settings(config, section)
    if not settings["api_key"]:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    try:
        response = OpenAI(
            api_key=settings["api_key"],
            base_url=settings["base_url"],
        ).chat.completions.create(
            model=settings["model"],
            messages=messages,
            temperature=temperature,
            max_tokens=settings["max_tokens"],
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception:
        return None
    if not response.choices:
        return None
    return (response.choices[0].message.content or "").strip() or None


class _BaseRagSystem(MemorySystem):
    system_name = "rag_base"
    supports_saved_record_inspection = True
    supports_usage_metrics = True
    supports_exact_resume = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        self._records: list[IndexedEvidence] = []
        self._interactions: list[Interaction] = []
        self._last_person = "User"

    def _state_path(self) -> str:
        state_root = self.config.get("results", {}).get("state_dir") or self.config.get(
            "state_dir", "results/memory_state"
        )
        return os.path.join(str(state_root), self.system_name, f"{self.run_id}.json")

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        record_text = _stream_record_text(stream_segment, lang=self.lang)
        extracted = self._extract_records(
            record_text,
            metadata={
                "record_type": "first_person_context_record",
                "time_range": stream_segment.time_range or "",
                "clip": f"{stream_segment.participant or ''}/{stream_segment.day or ''}".strip("/"),
                "day": stream_segment.day or "",
                "record_person": self._last_person,
                "segment_id": stream_segment.segment_id,
            },
        )
        self._records.extend(extracted)

    def _extract_records(
        self,
        content: str,
        metadata: dict[str, Any],
    ) -> list[IndexedEvidence]:
        payload = {
            "record_type": metadata.get("record_type", ""),
            "kind": "segment",
            "metadata": metadata,
            "content": content,
        }
        raw_text = _call_llm(
            [
                {"role": "system", "content": _extraction_system_prompt(self.lang)},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            config=self.config,
            section=self.system_name,
            temperature=0.0,
        )
        memories = _parse_memories_json(raw_text or "")
        if not memories:
            return [
                IndexedEvidence(
                    text=normalize_space(content),
                    source="first_person_context_record",
                    day=str(metadata.get("day", "")),
                    segment_id=metadata.get("segment_id"),
                    metadata={
                        **metadata,
                        "extraction_status": "raw_record_without_llm_extraction",
                    },
                )
            ]

        records = []
        for memory in memories:
            text = str(
                memory.get("memory") or memory.get("content") or memory.get("summary") or ""
            ).strip()
            if not text:
                continue
            records.append(
                IndexedEvidence(
                    text=normalize_space(text),
                    source="rag_extracted_memory",
                    day=str(metadata.get("day", "")),
                    segment_id=metadata.get("segment_id"),
                    metadata={
                        **metadata,
                        "category": memory.get("category", ""),
                        "participants": memory.get("participants", []),
                        "keywords": memory.get("keywords", []),
                        "extraction_status": "extracted",
                    },
                )
            )
        return records

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        scored = [
            (token_overlap_score(query, record.text), record) for record in self._records
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            record.to_dict(score=score)
            for score, record in scored[:top_k]
            if score > 0 or top_k == 1
        ]

    def generate_response(self, user_request: str) -> str:
        matches = self.retrieve_memory(user_request, top_k=self.retrieval_top_k)
        feedback_notes = [item.feedback for item in self._interactions if item.feedback]
        if not matches and not feedback_notes:
            return _STR.get(self.lang, _STR["en"])["no_memory"]

        parts: list[str] = []
        if matches:
            snippets = "\n".join(f"- {item['text']}" for item in matches)
            llm_answer = _call_llm(
                [
                    {
                        "role": "system",
                        "content": _STR.get(self.lang, _STR["en"])["gen_system_prompt"].format(
                            person=self._last_person
                        ),
                    },
                    {
                        "role": "user",
                        "content": _STR.get(self.lang, _STR["en"])["gen_user_prompt"].format(
                            snippets=snippets, user_request=user_request
                        ),
                    },
                ],
                config=self.config,
                section=self.system_name,
            )
            parts.append(llm_answer or _STR.get(self.lang, _STR["en"])["retrieved_memories"].format(
                snippets=snippets
            ))
        if feedback_notes:
            parts.append(_STR.get(self.lang, _STR["en"])["related_feedback"].format(
                feedback=feedback_notes[-1]
            ))
        return " ".join(parts)

    def generate_response_with_feedback(
        self,
        user_request: str,
        feedback: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        prior_answer = ""
        for message in reversed(history or []):
            if message.get("role") == "assistant":
                prior_answer = message.get("content", "")
                break
        answer = prior_answer or self.generate_response(user_request)
        llm_answer = _call_llm(
            [
                {
                    "role": "system",
                    "content": _STR.get(self.lang, _STR["en"])["feedback_system_prompt"].format(
                        person=self._last_person
                    ),
                },
                *list(history or [])[-4:],
                {"role": "user", "content": feedback or _STR.get(self.lang, _STR["en"])["please_reanswer"]},
            ],
            config=self.config,
            section=self.system_name,
        )
        return llm_answer or _STR.get(self.lang, _STR["en"])["feedback_fallback"].format(
            answer=answer, feedback=feedback
        )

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
        self._records.extend(
            self._extract_records(
                _interaction_text(interaction, self._last_person, lang=self.lang),
                metadata={
                    "record_type": "assistant_interaction",
                    "record_person": self._last_person,
                },
            )
        )

    def reset_memories(self) -> None:
        self._records.clear()
        self._interactions.clear()

    def save_memories(self) -> None:
        path = self._state_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "records": [record.to_dict(score=1.0) for record in self._records],
                    "interactions": [
                        {
                            "user_request": item.user_request,
                            "answer": item.answer,
                            "feedback": item.feedback,
                            "revised_answer": item.revised_answer,
                            "metadata": item.metadata,
                        }
                        for item in self._interactions
                    ],
                    "last_person": self._last_person,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    def load_memories(self) -> None:
        path = self._state_path()
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self._records = [
            IndexedEvidence(
                text=str(item.get("text", "")),
                source=str(item.get("source", "")),
                participant=item.get("participant"),
                day=item.get("day"),
                segment_id=item.get("segment_id"),
                timestamp=item.get("timestamp"),
                metadata=dict(item.get("metadata", {})),
            )
            for item in payload.get("records", [])
        ]
        self._interactions = [
            Interaction(
                user_request=str(item.get("user_request", "")),
                answer=str(item.get("answer", "")),
                feedback=item.get("feedback"),
                revised_answer=item.get("revised_answer"),
                metadata=dict(item.get("metadata", {})),
            )
            for item in payload.get("interactions", [])
        ]
        self._last_person = str(payload.get("last_person", "User"))

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        return [record.to_dict(score=1.0) for record in self._records]

    def diagnostics(self) -> dict[str, Any]:
        return {
            "saved_records": len(self._records),
            "storage_chars": sum(len(record.text) for record in self._records),
            "interactions": len(self._interactions),
        }


class RagExtractedSystem(_BaseRagSystem):
    """RAG baseline that extracts compact memories before retrieval."""

    system_name = "rag_extracted"
