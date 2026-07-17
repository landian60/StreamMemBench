"""A-Mem system entry point."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

from streammembench.memory.base import (
    Interaction,
    MemorySystem,
    MemorySystemUnavailableError,
)
from streammembench.memory.baselines.rag_extracted import (
    _call_llm,
    _interaction_text,
    _record_person,
    _stream_record_text,
)
from streammembench.schemas.stream import StreamSegment


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("memory_systems", {}).get("a_mem", config.get("a_mem", {})))


def _add_a_mem_path(config: dict[str, Any]) -> None:
    env_path = os.environ.get("STREAMMEMBENCH_A_MEM_PATH")
    configured_path = _settings(config).get("path")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if configured_path:
        candidates.append(Path(str(configured_path)).expanduser())
    candidates.append(Path(__file__).resolve().parents[4] / "baselines" / "a-mem")

    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _embedding_model(settings: dict[str, Any]) -> str:
    embedding = dict(settings.get("embedding", {}))
    return (
        str(embedding.get("model") or "")
        or os.environ.get("MEMORY_EMBEDDING_MODEL")
        or os.environ.get("STREAMMEMBENCH_EMBEDDING_MODEL")
        or "BAAI/bge-m3"
    )


def _llm_config(settings: dict[str, Any]) -> dict[str, Any]:
    llm = dict(settings.get("llm", {}))
    return {
        "model": llm.get("model")
        or os.environ.get("MEMORY_LLM_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or "deepseek-v4-pro",
        "api_key": llm.get("api_key")
        or os.environ.get("MEMORY_LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
        "base_url": llm.get("base_url")
        or os.environ.get("MEMORY_LLM_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.deepseek.com",
    }


def _memory_text(note: Any) -> str:
    if isinstance(note, dict):
        return str(note.get("content") or note.get("memory") or note.get("text") or "")
    return str(getattr(note, "content", "") or "")


def _record_from_note(
    note: Any,
    memory_id: str | None = None,
    score: float = 0.0,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for attr in ("context", "category", "keywords", "tags", "timestamp", "links"):
        if isinstance(note, dict):
            value = note.get(attr)
        else:
            value = getattr(note, attr, None)
        if value not in (None, "", [], {}):
            metadata[attr] = value

    text = _memory_text(note)
    return {
        "text": text,
        "content": text,
        "source": "a_mem",
        "score": float(score or 0.0),
        "memory_id": memory_id
        or (str(note.get("id", "")) if isinstance(note, dict) else str(getattr(note, "id", ""))),
        "metadata": metadata,
    }


_STR = {
    "zh": {
        "no_memory": "我没有检索到足够的记忆来回答这个问题。",
        "gen_system_prompt": (
            "你是 {person} 的个人 AI 助手。你有权访问 {person} 的生活记录。\n"
            "请根据提供的记忆信息回答用户的问题。\n"
            "只能使用提供的信息，不要编造。如果信息不足，直接说你不清楚。\n"
            "用自然口语回答，像朋友聊天一样。"
        ),
        "gen_user_prompt": "相关记忆：\n{context}\n\n用户问题：{user_request}",
        "retrieved_memories": "我检索到的相关记忆是：\n{context}",
        "feedback_system_prompt": (
            "你是 {person} 的个人 AI 助手。用户对你的上一个回答给出了反馈，"
            "请根据反馈和记忆信息改进你的回答。\n"
            "把反馈中的信息自然地融入你的回答中。用自然口语回答。"
        ),
        "related_feedback": "相关反馈：{feedback}",
        "memory_label": "相关记忆",
        "please_reanswer": "请重新回答。",
        "feedback_fallback": "根据反馈修正：{feedback}",
    },
    "en": {
        "no_memory": "I don't have enough memories to answer this question.",
        "gen_system_prompt": (
            "You are {person}'s personal AI assistant. You have access to "
            "{person}'s life records.\n"
            "Answer the user's question based on the provided memory information.\n"
            "Only use the provided information; do not fabricate. "
            "If the information is insufficient, say you don't know.\n"
            "Answer in natural conversational language, like chatting with a friend."
        ),
        "gen_user_prompt": "Related memories:\n{context}\n\nUser question: {user_request}",
        "retrieved_memories": "The relevant memories I retrieved are:\n{context}",
        "memory_label": "Related memories",
        "feedback_system_prompt": (
            "You are {person}'s personal AI assistant. The user gave feedback "
            "on your previous answer. Improve your answer based on the feedback "
            "and memory information.\n"
            "Naturally incorporate the feedback information into your answer. "
            "Answer in natural conversational language."
        ),
        "related_feedback": "Related feedback: {feedback}",
        "please_reanswer": "Please answer again.",
        "feedback_fallback": "Revised based on feedback: {feedback}",
    },
}


class AMemSystem(MemorySystem):
    system_name = "a_mem"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        settings = _settings(self.config)
        _add_a_mem_path(self.config)
        try:
            from agentic_memory.memory_system import AgenticMemorySystem
        except Exception as exc:
            raise MemorySystemUnavailableError(
                "a_mem is registered but is not ready to run. Install the A-Mem "
                "dependencies in the active Python environment or run with the local "
                "A-Mem environment, then set STREAMMEMBENCH_A_MEM_PATH if needed. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        llm = _llm_config(settings)
        if llm.get("base_url"):
            os.environ.setdefault("OPENAI_BASE_URL", str(llm["base_url"]))
            os.environ.setdefault("OPENAI_API_BASE", str(llm["base_url"]))
        if llm.get("api_key"):
            os.environ.setdefault("OPENAI_API_KEY", str(llm["api_key"]))

        try:
            self._memory = AgenticMemorySystem(
                model_name=str(settings.get("model_name") or _embedding_model(settings)),
                llm_backend=str(settings.get("llm_backend", "openai")),
                llm_model=str(settings.get("llm_model") or llm["model"]),
                evo_threshold=int(settings.get("evo_threshold", 100)),
                api_key=llm.get("api_key"),
            )
            self._patch_openai_base_url(llm)
        except Exception as exc:
            self._raise_runtime_error("initialization", exc)

        self._last_person = "User"
        self._interactions: list[Interaction] = []

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        raise MemorySystemUnavailableError(
            f"a_mem is registered but is not ready to run. A-Mem failed during "
            f"{operation}. Check configs/memory_systems/a_mem.yaml and the active "
            f"Python environment. Original error: {type(exc).__name__}: {exc}"
        ) from exc

    def _patch_openai_base_url(self, llm: dict[str, Any]) -> None:
        controller = getattr(getattr(self._memory, "llm_controller", None), "llm", None)
        if controller is None or not llm.get("base_url"):
            return
        try:
            from openai import OpenAI

            controller.client = OpenAI(
                api_key=llm.get("api_key"),
                base_url=str(llm["base_url"]),
            )
        except Exception:
            return

    def _analyze_metadata(self, content: str) -> dict[str, Any]:
        try:
            metadata = self._memory.analyze_content(content)
        except Exception:
            return {}
        if not isinstance(metadata, dict):
            return {}
        out: dict[str, Any] = {}
        for key in ("keywords", "tags"):
            value = metadata.get(key)
            if isinstance(value, list):
                out[key] = [str(item) for item in value if str(item).strip()][:20]
        context = metadata.get("context")
        if isinstance(context, str) and context.strip() and context.strip().lower() != "general":
            out["context"] = context.strip()
        return {key: value for key, value in out.items() if value not in (None, "", [], {})}

    def _add_note(self, content: str, metadata: dict[str, Any] | None = None) -> str:
        text = content.strip()
        if not text:
            return ""
        note_metadata = self._analyze_metadata(text)
        time_range = str((metadata or {}).get("time_range", ""))
        timestamp = re.sub(r"[^0-9]", "", time_range)[:6]
        if not timestamp:
            timestamp = time.strftime("%H%M%S")
        supported_fields = {"keywords", "links", "context", "category", "tags"}
        note_metadata = {
            key: value for key, value in note_metadata.items() if key in supported_fields
        }
        try:
            return str(self._memory.add_note(text, time=f"{timestamp}00", **note_metadata))
        except Exception as exc:
            self._raise_runtime_error("memory write", exc)

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        self._add_note(
            _stream_record_text(stream_segment, lang=self.lang),
            {
                "record_type": "first_person_context_record",
                "record_person": self._last_person,
                "day": stream_segment.day or "",
                "segment_id": stream_segment.segment_id,
                "time_range": stream_segment.time_range or "",
            },
        )

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        try:
            results = self._memory.search_agentic(query, k=max(1, int(top_k or 10)))
        except Exception as exc:
            self._raise_runtime_error("retrieval", exc)
        records: list[dict[str, Any]] = []
        for item in results or []:
            if not isinstance(item, dict):
                records.append(_record_from_note(item))
                continue
            records.append(
                {
                    "text": str(item.get("content", "")),
                    "content": str(item.get("content", "")),
                    "source": "a_mem",
                    "score": float(item.get("score", 0.0) or 0.0),
                    "memory_id": item.get("id"),
                    "metadata": {
                        key: item.get(key)
                        for key in ("context", "keywords", "tags", "timestamp", "category")
                        if item.get(key) not in (None, "", [], {})
                    },
                }
            )
        return records

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        memories = getattr(self._memory, "memories", {}) or {}
        if isinstance(memories, dict):
            iterable = memories.items()
        else:
            iterable = enumerate(memories)
        for memory_id, note in iterable:
            record = _record_from_note(note, str(memory_id))
            if record.get("text"):
                records.append(record)
        return records

    def diagnostics(self) -> dict[str, Any]:
        records = self.inspect_memory_records()
        return {
            "saved_records": len(records),
            "storage_chars": sum(len(str(record.get("text") or "")) for record in records),
            "interactions": len(self._interactions),
        }

    def generate_response(self, user_request: str) -> str:
        records = self.retrieve_memory(user_request, top_k=self.retrieval_top_k)
        context = "\n".join(f"- {record['text']}" for record in records if record.get("text"))
        s = _STR.get(self.lang, _STR["en"])
        if not context:
            return s["no_memory"]
        answer = _call_llm(
            [
                {
                    "role": "system",
                    "content": s["gen_system_prompt"].format(person=self._last_person),
                },
                {
                    "role": "user",
                    "content": s["gen_user_prompt"].format(context=context, user_request=user_request),
                },
            ],
            config=self.config,
            section=self.system_name,
        )
        return answer or s["retrieved_memories"].format(context=context)

    def generate_response_with_feedback(
        self,
        user_request: str,
        feedback: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        retrieval_query = f"{user_request}\n{feedback}".strip()
        records = self.retrieve_memory(retrieval_query, top_k=self.retrieval_top_k)
        context = "\n".join(f"- {record['text']}" for record in records if record.get("text"))
        s = _STR.get(self.lang, _STR["en"])
        system_prompt = s["feedback_system_prompt"].format(person=self._last_person)
        if context:
            system_prompt = f"{system_prompt}\n\n{s['memory_label']}:\n{context}"
        answer = _call_llm(
            [
                {"role": "system", "content": system_prompt},
                *list(history or [])[-4:],
                {"role": "user", "content": feedback or s["please_reanswer"]},
            ],
            config=self.config,
            section=self.system_name,
        )
        return answer or s["feedback_fallback"].format(feedback=feedback)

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
        self._add_note(
            _interaction_text(interaction, self._last_person, lang=self.lang),
            {
                "record_type": "assistant_interaction",
                "record_person": self._last_person,
            },
        )

    def reset_memories(self) -> None:
        try:
            self._memory.memories.clear()
            self._memory.consolidate_memories()
        except Exception:
            pass
        self._interactions.clear()
