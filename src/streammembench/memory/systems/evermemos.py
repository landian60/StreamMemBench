"""EverMemOS system entry point."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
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
    return dict(config.get("memory_systems", {}).get("evermemos", config.get("evermemos", {})))


def _safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value or "")).strip("_")


def _memory_text_chars(memory: Any) -> int:
    if not isinstance(memory, dict):
        return len(str(memory))
    total = 0
    for key in ("content", "memory", "summary", "episode", "subject", "definition", "concept"):
        if memory.get(key):
            total += len(str(memory[key]))
    return total


def _memory_text(memory: Any) -> str:
    if not isinstance(memory, dict):
        return str(memory)
    parts = []
    for key in ("subject", "summary", "episode", "content", "memory"):
        value = str(memory.get(key) or "").strip()
        if value:
            parts.append(value)
    return " ".join(parts) if parts else json.dumps(memory, ensure_ascii=False, sort_keys=True)


def _event_metadata(event: dict[str, Any]) -> dict[str, Any]:
    if event.get("type") == "first_person_context_record":
        return {
            "record_type": "first_person_context_record",
            "time_range": event.get("time_range", ""),
            "clip": event.get("clip") or event.get("video", ""),
            "video": event.get("video", ""),
            "day": event.get("day", ""),
            "record_person": event.get("record_person", ""),
            "segment_id": event.get("segment_id"),
            "num_raw_evidence": event.get("num_raw_evidence"),
        }
    if event.get("type") == "assistant_interaction":
        return {
            "record_type": "assistant_interaction",
            "record_person": event.get("record_person", ""),
        }
    return {
        "record_type": event.get("type", "legacy_event"),
        "time_range": event.get("time_range", ""),
        "video": event.get("video", ""),
        "start": event.get("start", ""),
    }


def _segment_event(stream_segment: StreamSegment, record_person: str, lang: str = "zh") -> dict[str, Any]:
    text = _stream_record_text(stream_segment, lang=lang)
    return {
        "start": "00:00:00",
        "type": "first_person_context_record",
        "text": text,
        "record_person": record_person,
        "day": stream_segment.day,
        "video": f"{stream_segment.participant or ''}/{stream_segment.day or ''}",
        "clip": f"{stream_segment.participant or ''}/{stream_segment.day or ''}",
        "time_range": stream_segment.time_range,
        "segment_id": stream_segment.segment_id,
        "num_raw_evidence": len(stream_segment.observations),
    }


class _EverMemOSClient:
    def __init__(
        self,
        base_url: str,
        group_id: str,
        *,
        store_timeout_s: int = 30,
        retrieve_timeout_s: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.group_id = group_id
        self._counter = 0
        self._saved_memories: list[dict[str, Any]] = []
        self._storage_chars = 0
        self._empty_store_events = 0
        self._store_timeout_s = int(os.environ.get("EVERMEMOS_STORE_TIMEOUT", store_timeout_s))
        self._retrieve_timeout_s = int(
            os.environ.get("EVERMEMOS_RETRIEVE_TIMEOUT", retrieve_timeout_s)
        )

    def _post_json(self, path: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health_check(self) -> None:
        try:
            req = urllib.request.Request(f"{self.base_url}/openapi.json", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise MemorySystemUnavailableError(
                "evermemos is registered but is not ready to run. The EverMemOS API "
                f"server is not reachable at {self.base_url}. Start the service or set "
                "EVERMEMOS_BASE_URL/configs/memory_systems/evermemos.yaml. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        paths = data.get("paths", {}) if isinstance(data, dict) else {}
        if "/api/v3/agentic/memorize" not in paths:
            raise MemorySystemUnavailableError(
                "evermemos is registered but is not ready to run. The configured "
                f"server at {self.base_url} does not expose /api/v3/agentic/memorize."
            )

    def _remember_saved(self, saved_memories: Any) -> list[dict[str, Any]]:
        if not saved_memories:
            return []
        if not isinstance(saved_memories, list):
            saved_memories = [saved_memories]
        normalized = [memory for memory in saved_memories if isinstance(memory, dict)]
        self._saved_memories.extend(normalized)
        self._storage_chars += sum(_memory_text_chars(memory) for memory in normalized)
        return normalized

    def memory_records(self) -> list[dict[str, Any]]:
        return list(self._saved_memories)

    def store_events(self, events: list[dict[str, Any]], sender: str) -> list[dict[str, Any]]:
        saved: list[dict[str, Any]] = []
        for event in events:
            text = str(event.get("text") or event.get("content") or "").strip()
            if not text:
                continue
            start = str(event.get("start", "") or "")
            is_segment = event.get("type") == "first_person_context_record"
            is_interaction = event.get("type") == "assistant_interaction"
            if is_segment or is_interaction:
                content = text
            elif event.get("type") == "dialog":
                content = f"[{start}] {text.split(chr(10))[0]}"
            else:
                content = f"[{start}] {text}" if start else text
            if not content:
                continue
            create_time = (
                str(event.get("create_time"))
                if event.get("create_time")
                else (f"2025-01-01T{start}" if start else None)
            )
            scene = (
                "first_person_context_record"
                if is_segment
                else ("assistant_interaction" if is_interaction else "conversation")
            )
            new_saved = self.store(
                content=content,
                sender=sender,
                create_time=create_time,
                scene=scene,
                scene_desc=_event_metadata(event) if (is_segment or is_interaction) else None,
                force_complete_segment=is_segment,
                enable_semantic_extraction=not (is_segment or is_interaction),
                enable_event_log_extraction=not (is_segment or is_interaction),
            )
            if not new_saved:
                self._empty_store_events += 1
                continue
            saved.extend(new_saved)
        return saved

    def store(
        self,
        content: str,
        *,
        sender: str,
        create_time: str | None = None,
        scene: str = "conversation",
        scene_desc: dict[str, Any] | None = None,
        force_complete_segment: bool = False,
        enable_semantic_extraction: bool = True,
        enable_event_log_extraction: bool = True,
    ) -> list[dict[str, Any]]:
        self._counter += 1
        payload: dict[str, Any] = {
            "message_id": f"streammembench_{self._counter}",
            "create_time": create_time or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sender": sender,
            "sender_name": sender,
            "type": "text",
            "content": content,
            "group_id": self.group_id,
            "group_name": self.group_id,
            "scene": scene,
            "enable_semantic_extraction": enable_semantic_extraction,
            "enable_event_log_extraction": enable_event_log_extraction,
        }
        if scene_desc:
            payload["scene_desc"] = scene_desc
        if force_complete_segment:
            payload["force_complete_segment"] = True
        data = self._post_json(
            "/api/v3/agentic/memorize",
            payload,
            timeout_s=self._store_timeout_s,
        )
        if data.get("status") != "ok":
            raise RuntimeError(data.get("message") or data)
        result = data.get("result", {}) if isinstance(data.get("result"), dict) else {}
        return self._remember_saved(result.get("saved_memories") or [])

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        payload = {
            "query": query,
            "top_k": top_k,
            "data_source": "episode",
            "retrieval_mode": "rrf",
            "memory_scope": "group",
            "group_id": self.group_id,
        }
        data = self._post_json(
            "/api/v3/agentic/retrieve_lightweight",
            payload,
            timeout_s=self._retrieve_timeout_s,
        )
        if data.get("status") != "ok":
            raise RuntimeError(data.get("message") or data)
        result = data.get("result", {}) if isinstance(data.get("result"), dict) else {}
        memories = result.get("memories", [])
        return [memory for memory in memories if isinstance(memory, dict)]

    def memory_count(self) -> int:
        return len(self._saved_memories)

    def storage_chars(self) -> int:
        return self._storage_chars

    def empty_store_events(self) -> int:
        return self._empty_store_events

    def reset_local_state(self) -> None:
        self._counter = 0
        self._saved_memories.clear()
        self._storage_chars = 0
        self._empty_store_events = 0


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
        "feedback_system_prompt": (
            "You are {person}'s personal AI assistant. The user gave feedback "
            "on your previous answer. Improve your answer based on the feedback "
            "and memory information.\n"
            "Naturally incorporate the feedback information into your answer. "
            "Answer in natural conversational language."
        ),
        "memory_label": "Related memories",
        "please_reanswer": "Please answer again.",
        "feedback_fallback": "Revised based on feedback: {feedback}",
    },
}


class EverMemosSystem(MemorySystem):
    system_name = "evermemos"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        settings = _settings(self.config)
        base_url = str(
            settings.get("base_url")
            or os.environ.get("EVERMEMOS_BASE_URL")
            or "http://localhost:8006"
        )
        self._user_id = str(settings.get("user_id", "streammembench"))
        self._group_id = str(
            settings.get("group_id")
            or f"streammembench_{_safe_id(self._user_id)}_{_safe_id(run_id)}"
        )
        self._client = _EverMemOSClient(
            base_url=base_url,
            group_id=self._group_id,
            store_timeout_s=int(settings.get("store_timeout_s", 30)),
            retrieve_timeout_s=int(settings.get("retrieve_timeout_s", 60)),
        )
        self._client.health_check()
        self._last_person = "User"
        self._interactions: list[Interaction] = []

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        if isinstance(exc, MemorySystemUnavailableError):
            raise exc
        if isinstance(exc, urllib.error.URLError):
            detail = f"{type(exc).__name__}: {exc.reason}"
        else:
            detail = f"{type(exc).__name__}: {exc}"
        raise MemorySystemUnavailableError(
            f"evermemos is registered but is not ready to run. EverMemOS failed during "
            f"{operation}. Check configs/memory_systems/evermemos.yaml and the API "
            f"service state. Original error: {detail}"
        ) from exc

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        try:
            self._client.store_events(
                [_segment_event(stream_segment, self._last_person, lang=self.lang)],
                sender=self._last_person,
            )
        except Exception as exc:
            self._raise_runtime_error("stream ingestion", exc)

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        try:
            memories = self._client.search(query=query, top_k=max(1, int(top_k or 10)))
        except Exception as exc:
            self._raise_runtime_error("retrieval", exc)
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for memory in memories:
            text = _memory_text(memory)
            signature = " ".join(text.split())
            if not signature or signature in seen:
                continue
            seen.add(signature)
            records.append(
                {
                    "text": text,
                    "content": text,
                    "source": "evermemos",
                    "score": float(memory.get("score", memory.get("rrf_score", 0.0)) or 0.0),
                    "metadata": {
                        key: value
                        for key, value in memory.items()
                        if key not in {"content", "memory", "summary", "episode", "subject"}
                    },
                }
            )
            if len(records) >= top_k:
                break
        if not records:
            for memory in self._client.memory_records()[:top_k]:
                text = _memory_text(memory)
                if text:
                    records.append(
                        {
                            "text": text,
                            "content": text,
                            "source": "evermemos_saved",
                            "score": 0.0,
                            "metadata": {
                                key: value
                                for key, value in memory.items()
                                if key not in {"content", "memory", "summary", "episode", "subject"}
                            },
                        }
                    )
        return records

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        records = []
        for memory in self._client.memory_records():
            text = _memory_text(memory)
            if text:
                records.append(
                    {
                        "text": text,
                        "content": text,
                        "source": "evermemos_saved",
                        "score": 0.0,
                        "metadata": {
                            key: value
                            for key, value in memory.items()
                            if key not in {"content", "memory", "summary", "episode", "subject"}
                        },
                    }
                )
        return records

    def diagnostics(self) -> dict[str, Any]:
        return {
            "saved_records": self._client.memory_count(),
            "storage_chars": self._client.storage_chars(),
            "empty_store_events": self._client.empty_store_events(),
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
        records = self.retrieve_memory(
            f"{user_request}\n{feedback}".strip(),
            top_k=self.retrieval_top_k,
        )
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
        try:
            self._client.store_events(
                [
                    {
                        "type": "assistant_interaction",
                        "text": _interaction_text(interaction, self._last_person, lang=self.lang),
                        "record_person": self._last_person,
                    }
                ],
                sender=self._last_person,
            )
        except Exception as exc:
            self._raise_runtime_error("interaction storage", exc)

    def reset_memories(self) -> None:
        self._interactions.clear()
        self._client.reset_local_state()
