"""Mem0 system entry point."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, NoReturn

from streammembench.config import merge_config_data
from streammembench.memory.base import (
    Interaction,
    MemorySystem,
    MemorySystemUnavailableError,
)
from streammembench.memory.baselines.rag_extracted import _call_llm
from streammembench.schemas.stream import StreamSegment

_FIRST_PERSON_RECORD_EXTRACTION_PROMPTS = {
    "zh": (
        "输入是一段完整的第一视角情景记录，不是用户向助手提出的问题。"
        "将 [description] 理解为记录人观察到或正在做的情景，"
        "将 [dialog] 理解为该时间窗口内听到或参与的对话。"
        "只保存记录中明确发生、明确说出、或对记录人可回忆的事件与事实；"
        "按同一任务或同一互动主题合并相邻动作，不要逐行抽取；"
        "优先保存少量高信息密度的场景级记忆，包括具体互动、物品、地点、需求和结果。"
        "输出规模要可控，通常 3 到 8 条，复杂片段最多 12 条；"
        "宁可合并同一互动主题，也不要逐句展开。"
        "不要把记录格式说明本身当作记忆，不要推测未来习惯或偏好。"
    ),
    "en": (
        "The input is a complete first-person context record, not a user question to an assistant. "
        "Treat [description] as what the recorder observes or is doing, "
        "and [dialog] as conversations heard or participated in during the time window. "
        "Only save events and facts that clearly occurred, were stated, or are recallable "
        "by the recorder; merge adjacent actions under the same task or interaction topic "
        "rather than extracting line-by-line. "
        "Prioritize a small number of high-information-density scene-level memories, "
        "including specific interactions, items, locations, needs, and outcomes. "
        "Keep the output scale controllable: typically 3–8 items, at most 12 for complex segments. "
        "Prefer merging under the same interaction topic over sentence-by-sentence expansion. "
        "Do not treat format descriptions as memories; do not speculate about future habits or preferences."
    ),
}


def _extraction_instructions(lang: str) -> str:
    return _FIRST_PERSON_RECORD_EXTRACTION_PROMPTS.get(lang, _FIRST_PERSON_RECORD_EXTRACTION_PROMPTS["en"])


def _mem0_settings(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("memory_systems", {}).get("mem0", config.get("mem0", {})))


def _safe_path_part(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return safe.strip("._") or "run"


def _default_memory_config(settings: dict[str, Any], run_id: str) -> dict[str, Any]:
    run_part = _safe_path_part(run_id)
    state_root = Path(str(settings.get("state_dir", "results/memory_state/mem0"))).expanduser()
    state_dir = state_root / run_part
    collection_name = str(settings.get("collection_name", f"streammembench_mem0_{run_part}"))
    llm_settings = dict(settings.get("llm", {}))
    embedding_settings = dict(settings.get("embedding", {}))
    default_config: dict[str, Any] = {
        "llm": {
            "provider": llm_settings.get("provider", "deepseek"),
            "config": {
                "model": llm_settings.get(
                    "model",
                    os.environ.get("MEMORY_LLM_MODEL")
                    or os.environ.get("DEEPSEEK_MODEL")
                    or "deepseek-v4-pro",
                ),
                "api_key": llm_settings.get("api_key")
                or os.environ.get("MEMORY_LLM_API_KEY")
                or os.environ.get("DEEPSEEK_API_KEY")
                or os.environ.get("OPENAI_API_KEY"),
                "deepseek_base_url": llm_settings.get("base_url")
                or os.environ.get("MEMORY_LLM_BASE_URL")
                or os.environ.get("DEEPSEEK_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.deepseek.com",
                "temperature": float(llm_settings.get("temperature", 0.2)),
                "max_tokens": int(llm_settings.get("max_tokens", 8192)),
            },
        },
        "embedder": {
            "provider": embedding_settings.get("provider", "huggingface"),
            "config": {
                "model": embedding_settings.get("model", "BAAI/bge-m3"),
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "path": str(state_dir / "qdrant"),
                "on_disk": bool(settings.get("on_disk", False)),
                "embedding_model_dims": int(embedding_settings.get("dims", 1024)),
            },
        },
        "history_db_path": str(state_dir / "history.db"),
    }
    return merge_config_data(default_config, settings.get("config", {}))


def _add_mem0_path(config: dict[str, Any]) -> None:
    env_path = os.environ.get("STREAMMEMBENCH_MEM0_PATH")
    configured_path = _mem0_settings(config).get("path")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if configured_path:
        candidates.append(Path(str(configured_path)).expanduser())
    candidates.append(Path(__file__).resolve().parents[4] / "baselines" / "mem0")

    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _record_person(participant: str | None) -> str:
    raw = str(participant or "User")
    parts = raw.split("_", 1)
    return parts[1].capitalize() if len(parts) > 1 else raw


_MEM0_STREAM_LABELS = {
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
    labels = _MEM0_STREAM_LABELS.get(lang, _MEM0_STREAM_LABELS["en"])
    lines = []
    for index, observation in enumerate(stream_segment.observations):
        stream_index = observation.metadata.get("stream_index", index)
        lines.append(f"[{stream_index}][{observation.source}] {observation.text}")
    if not lines:
        lines = [line.strip() for line in stream_segment.text.splitlines() if line.strip()]
    return "\n".join(
        [
            f"{labels['recorder']}: {_record_person(stream_segment.participant)}",
            f"{labels['date']}: {stream_segment.day or ''}",
            f"{labels['time_window']}: {stream_segment.time_range or ''}",
            f"{labels['video_clip']}: {stream_segment.participant or ''}/{stream_segment.day or ''}",
            f"{labels['first_person']}:",
            *lines,
        ]
    )


def _segment_metadata(stream_segment: StreamSegment) -> dict[str, Any]:
    return {
        "source": "first_person_context_record",
        "record_type": "first_person_context_record",
        "participant": stream_segment.participant,
        "day": stream_segment.day,
        "segment_id": stream_segment.segment_id,
        "time_range": stream_segment.time_range,
        "record_person": _record_person(stream_segment.participant),
        "num_raw_evidence": len(stream_segment.observations),
    }


_STR = {
    "zh": {
        "no_memory": "我没有检索到足够的记忆来回答这个问题。",
        "gen_system_prompt": (
            "你是用户的个人 AI 助手。你有权访问用户的生活记录。\n"
            "请根据提供的记忆信息回答用户的问题。\n"
            "只能使用提供的信息，不要编造。如果信息不足，直接说你不清楚。\n"
            "用自然口语回答，像朋友聊天一样。"
        ),
        "gen_user_prompt": "相关记忆：\n{context}\n\n用户问题：{user_request}",
        "retrieved_memories": "我检索到的相关记忆是：\n{context}",
        "related_feedback": "相关反馈：{feedback}",
        "feedback_system_prompt": (
            "你是用户的个人 AI 助手。用户对你的上一个回答给出了反馈，"
            "请根据反馈和记忆信息改进你的回答。\n"
            "把反馈中的信息自然地融入你的回答中。用自然口语回答。"
        ),
        "memory_label": "相关记忆",
        "please_reanswer": "请重新回答。",
        "feedback_fallback": "根据反馈修正：{feedback}",
        "user_says": "用户对 AI 说",
        "ai_answer": "AI 回答",
        "user_feedback": "用户反馈",
        "ai_revised": "AI 改进回答",
    },
    "en": {
        "no_memory": "I don't have enough memories to answer this question.",
        "gen_system_prompt": (
            "You are the user's personal AI assistant. You have access to the user's "
            "life records.\n"
            "Answer the user's question based on the provided memory information.\n"
            "Only use the provided information; do not fabricate. "
            "If the information is insufficient, say you don't know.\n"
            "Answer in natural conversational language, like chatting with a friend."
        ),
        "gen_user_prompt": "Related memories:\n{context}\n\nUser question: {user_request}",
        "retrieved_memories": "The relevant memories I retrieved are:\n{context}",
        "related_feedback": "Related feedback: {feedback}",
        "feedback_system_prompt": (
            "You are the user's personal AI assistant. The user gave feedback "
            "on your previous answer. Improve your answer based on the feedback "
            "and memory information.\n"
            "Naturally incorporate the feedback information into your answer. "
            "Answer in natural conversational language."
        ),
        "memory_label": "Related memories",
        "please_reanswer": "Please answer again.",
        "feedback_fallback": "Revised based on feedback: {feedback}",
        "user_says": "User says to AI",
        "ai_answer": "AI Answer",
        "user_feedback": "User Feedback",
        "ai_revised": "AI Revised Answer",
    },
}


class Mem0System(MemorySystem):
    system_name = "mem0"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        settings = _mem0_settings(self.config)
        _add_mem0_path(self.config)
        try:
            from mem0 import Memory
        except ImportError as exc:
            raise MemorySystemUnavailableError(
                "Mem0 is not importable. Install mem0ai or set STREAMMEMBENCH_MEM0_PATH "
                "to a local Mem0 checkout."
            ) from exc

        memory_config = _default_memory_config(settings, run_id)
        try:
            self._memory = Memory.from_config(memory_config)
        except Exception as exc:
            raise MemorySystemUnavailableError(
                "mem0 is registered but is not ready to run. Mem0 failed during "
                "initialization. Check configs/memory_systems/mem0.yaml, the embedding "
                "model files, and the active Python environment. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc
        self._user_id = str(settings.get("user_id", "streammembench"))
        self._infer = bool(settings.get("infer", False))
        self._store_interactions = bool(settings.get("store_interactions", True))
        self._interactions: list[Interaction] = []

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        raise MemorySystemUnavailableError(
            f"Mem0 failed during {operation}. Check the Mem0 LLM, embedding, "
            f"and vector-store settings in configs/memory_systems/mem0.yaml. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc

    def _filters(self) -> dict[str, str]:
        return {"user_id": self._user_id, "run_id": self.run_id}

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        messages = [{"role": "user", "content": _stream_record_text(stream_segment, lang=self.lang)}]
        try:
            self._memory.add(
                messages,
                user_id=self._user_id,
                run_id=self.run_id,
                metadata=_segment_metadata(stream_segment),
                prompt=_extraction_instructions(self.lang),
                infer=self._infer,
            )
        except TypeError:
            try:
                self._memory.add(
                    messages,
                    user_id=self._user_id,
                    run_id=self.run_id,
                    metadata=_segment_metadata(stream_segment),
                    infer=self._infer,
                )
            except Exception as exc:
                self._raise_runtime_error("stream ingestion", exc)
        except Exception as exc:
            self._raise_runtime_error("stream ingestion", exc)

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        try:
            response = self._memory.search(query, top_k=top_k, filters=self._filters())
        except Exception as exc:
            self._raise_runtime_error("retrieval", exc)
        records = response.get("results", response if isinstance(response, list) else [])
        results: list[dict[str, Any]] = []
        for record in records:
            text = str(record.get("memory", record.get("text", "")))
            metadata = dict(record.get("metadata", {}))
            results.append(
                {
                    "text": text,
                    "source": metadata.get("source", "mem0"),
                    "score": float(record.get("score", 0.0)),
                    "memory_id": record.get("id"),
                    "metadata": metadata,
                }
            )
        return results

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        try:
            response = self._memory.get_all(filters=self._filters(), top_k=10000)
        except Exception:
            try:
                response = self._memory.get_all(filters={"user_id": self._user_id}, top_k=10000)
            except Exception:
                return []
        records = response.get("results", response if isinstance(response, list) else [])
        out: list[dict[str, Any]] = []
        for item in records:
            if not isinstance(item, dict):
                continue
            text = str(item.get("memory") or item.get("text") or item.get("content") or "")
            metadata = (
                dict(item.get("metadata", {}))
                if isinstance(item.get("metadata"), dict)
                else {}
            )
            if text:
                out.append(
                    {
                        "text": text,
                        "content": text,
                        "source": metadata.get("source", "mem0"),
                        "score": float(item.get("score", 0.0) or 0.0),
                        "memory_id": item.get("id"),
                        "metadata": metadata,
                    }
                )
        return out

    def diagnostics(self) -> dict[str, Any]:
        records = self.inspect_memory_records()
        return {
            "saved_records": len(records),
            "storage_chars": sum(len(str(record.get("text") or "")) for record in records),
            "interactions": len(self._interactions),
        }

    def generate_response(self, user_request: str) -> str:
        matches = self.retrieve_memory(user_request, top_k=self.retrieval_top_k)
        feedback_notes = [item.feedback for item in self._interactions if item.feedback]
        s = _STR.get(self.lang, _STR["en"])
        if not matches and not feedback_notes:
            return s["no_memory"]

        context = "\n".join(f"- {item['text']}" for item in matches if item.get("text"))
        answer = None
        if matches:
            answer = _call_llm(
                [
                    {"role": "system", "content": s["gen_system_prompt"]},
                    {
                        "role": "user",
                        "content": s["gen_user_prompt"].format(
                            context=context, user_request=user_request
                        ),
                    },
                ],
                config=self.config,
                section=self.system_name,
            )
        parts: list[str] = []
        if answer:
            parts.append(answer)
        elif context:
            parts.append(s["retrieved_memories"].format(context=context))
        if feedback_notes:
            parts.append(s["related_feedback"].format(feedback=feedback_notes[-1]))
        return " ".join(parts)

    def generate_response_with_feedback(
        self,
        user_request: str,
        feedback: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        matches = self.retrieve_memory(
            f"{user_request}\n{feedback}".strip(),
            top_k=self.retrieval_top_k,
        )
        context = "\n".join(f"- {item['text']}" for item in matches if item.get("text"))
        s = _STR.get(self.lang, _STR["en"])
        system_prompt = s["feedback_system_prompt"]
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
        if self._store_interactions:
            s = _STR.get(self.lang, _STR["en"])
            messages = [
                {"role": "user", "content": f"{s['user_says']}: {interaction.user_request}"},
                {"role": "assistant", "content": f"{s['ai_answer']}: {interaction.answer}"},
            ]
            if interaction.feedback:
                messages.append({"role": "user", "content": f"{s['user_feedback']}: {interaction.feedback}"})
            if interaction.revised_answer:
                messages.append(
                    {"role": "assistant", "content": f"{s['ai_revised']}: {interaction.revised_answer}"}
                )
            try:
                self._memory.add(
                    messages,
                    user_id=self._user_id,
                    run_id=self.run_id,
                    metadata={
                        "source": "assistant_interaction",
                        "record_type": "assistant_interaction",
                    },
                    infer=self._infer,
                )
            except Exception as exc:
                self._raise_runtime_error("interaction storage", exc)

    def reset_memories(self) -> None:
        try:
            self._memory.reset()
        except Exception:
            vector_store = getattr(self._memory, "vector_store", None)
            reset = getattr(vector_store, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass
            history = getattr(self._memory, "db", None) or getattr(
                self._memory,
                "history_manager",
                None,
            )
            reset = getattr(history, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass
        self._interactions.clear()
