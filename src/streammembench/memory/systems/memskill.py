"""MemSkill system entry point."""

from __future__ import annotations

import importlib.util
import os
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
    return dict(config.get("memory_systems", {}).get("memskill", config.get("memskill", {})))


def _memskill_root(config: dict[str, Any]) -> Path:
    env_path = os.environ.get("STREAMMEMBENCH_MEMSKILL_PATH")
    configured_path = _settings(config).get("path")
    if env_path:
        return Path(env_path).expanduser()
    if configured_path:
        return Path(str(configured_path)).expanduser()
    return Path(__file__).resolve().parents[4] / "baselines" / "memskill"


def _load_memory_bank_cls(config: dict[str, Any]) -> type[Any]:
    root = _memskill_root(config)
    memory_bank_path = root / "src" / "memory_bank.py"
    if not memory_bank_path.exists():
        raise MemorySystemUnavailableError(
            "memskill is registered but is not ready to run. MemSkill memory_bank.py "
            f"was not found at {memory_bank_path}. Set STREAMMEMBENCH_MEMSKILL_PATH."
        )
    spec = importlib.util.spec_from_file_location(
        "streammembench_memskill_memory_bank",
        memory_bank_path,
    )
    if spec is None or spec.loader is None:
        raise MemorySystemUnavailableError(
            f"memskill is registered but is not ready to run. Cannot load {memory_bank_path}."
        )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise MemorySystemUnavailableError(
            "memskill is registered but is not ready to run. Importing MemSkill "
            f"memory_bank.py failed. Original error: {type(exc).__name__}: {exc}"
        ) from exc
    return module.MemoryBank


def _item_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("content") or item.get("memory") or item.get("text") or "")
    return str(getattr(item, "content", "") or "")


def _item_metadata(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        metadata = item.get("metadata")
        return dict(metadata) if isinstance(metadata, dict) else {}
    metadata = getattr(item, "metadata", None)
    return dict(metadata) if isinstance(metadata, dict) else {}


_STR = {
    "zh": {
        "no_memory": "我没有检索到足够的记忆来回答这个问题。",
        "gen_system_prompt": (
            "你是 {person} 的个人 AI 助手。你有权访问 {person} 的 MemSkill 记忆。\n"
            "请根据检索到的记忆回答用户的问题。只能使用提供的信息，不要编造；"
            "如果信息不足，直接说你不清楚。先判断每条记忆是否直接支持当前问题，"
            "不要把无关记忆拼接成回答。用自然口语回答。"
        ),
        "gen_user_prompt": "相关记忆：\n{context}\n\n用户问题：{user_request}",
        "retrieved_memories": "我检索到的相关记忆是：\n{context}",
        "feedback_system_prompt": (
            "你是 {person} 的个人 AI 助手。用户对你的上一个回答给出了反馈，"
            "请根据反馈和检索到的 MemSkill 记忆改进你的回答。\n"
            "只能使用提供的信息，不要编造；优先修正反馈指出的问题，"
            "忽略与当前任务无直接关系的检索记忆。用自然口语回答。"
        ),
        "memory_label": "相关记忆",
        "please_reanswer": "请重新回答。",
        "feedback_fallback": "根据反馈修正：{feedback}",
    },
    "en": {
        "no_memory": "I don't have enough memories to answer this question.",
        "gen_system_prompt": (
            "You are {person}'s personal AI assistant. You have access to "
            "{person}'s MemSkill memories.\n"
            "Answer the user's question based on the retrieved memories. "
            "Only use the provided information; do not fabricate. "
            "If the information is insufficient, say you don't know. "
            "First assess whether each memory directly supports the current question; "
            "do not concatenate irrelevant memories into an answer. "
            "Answer in natural conversational language."
        ),
        "gen_user_prompt": "Related memories:\n{context}\n\nUser question: {user_request}",
        "retrieved_memories": "The relevant memories I retrieved are:\n{context}",
        "feedback_system_prompt": (
            "You are {person}'s personal AI assistant. The user gave feedback "
            "on your previous answer. Improve your answer based on the feedback "
            "and retrieved MemSkill memories.\n"
            "Only use the provided information; do not fabricate. "
            "Prioritize fixing the issues pointed out in the feedback; "
            "ignore retrieved memories not directly related to the current task. "
            "Answer in natural conversational language."
        ),
        "memory_label": "Related memories",
        "please_reanswer": "Please answer again.",
        "feedback_fallback": "Revised based on feedback: {feedback}",
    },
}


class MemSkillSystem(MemorySystem):
    system_name = "memskill"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        settings = _settings(self.config)
        try:
            memory_bank_cls = _load_memory_bank_cls(self.config)
            embedding = dict(settings.get("embedding", {}))
            self._embedding_model_name = str(embedding.get("model", "BAAI/bge-m3"))
            self._embedder: Any | None = None
            self._top_k = int(settings.get("top_k", 10))
            self._memory_bank = memory_bank_cls(
                retriever_name=str(settings.get("retriever", self._embedding_model_name)),
                top_k=self._top_k,
                state_encoder=None,
            )
        except MemorySystemUnavailableError:
            raise
        except Exception as exc:
            self._raise_runtime_error("initialization", exc)
        self._last_person = "User"
        self._interactions: list[Interaction] = []

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        raise MemorySystemUnavailableError(
            f"memskill is registered but is not ready to run. MemSkill failed during "
            f"{operation}. Check configs/memory_systems/memskill.yaml and the local "
            f"MemSkill checkout. Original error: {type(exc).__name__}: {exc}"
        ) from exc

    def _embedding(self, text: str) -> Any:
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self._embedding_model_name)
            except Exception as exc:
                self._raise_runtime_error("embedding model initialization", exc)
        return self._embedder.encode(text, normalize_embeddings=True)

    def _add_memory(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        text = str(content or "").strip()
        if not text:
            return
        try:
            self._memory_bank.add_memory(
                content=text,
                embedding=self._embedding(text),
                metadata={
                    "source": "streammembench_memorybank_insert",
                    **dict(metadata or {}),
                },
                operation_name="insert",
            )
        except Exception as exc:
            self._raise_runtime_error("memory write", exc)

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        self._add_memory(
            _stream_record_text(stream_segment, lang=self.lang),
            {
                "record_type": "first_person_context_record",
                "record_person": self._last_person,
                "day": stream_segment.day,
                "segment_id": stream_segment.segment_id,
                "time_range": stream_segment.time_range,
            },
        )

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if not getattr(self._memory_bank, "memories", None):
            return []
        try:
            memories, indices = self._memory_bank.retrieve(
                self._embedding(query),
                top_k=max(1, int(top_k or self._top_k)),
                use_state_encoder=False,
            )
        except Exception as exc:
            self._raise_runtime_error("retrieval", exc)
        all_items = list(getattr(self._memory_bank, "memories", []) or [])
        records: list[dict[str, Any]] = []
        for content, idx in zip(memories, indices, strict=False):
            metadata: dict[str, Any] = {}
            if 0 <= int(idx) < len(all_items):
                metadata = _item_metadata(all_items[int(idx)])
                text = _item_text(all_items[int(idx)]) or str(content)
            else:
                text = str(content)
            records.append(
                {
                    "text": text,
                    "content": text,
                    "source": "memskill",
                    "score": 0.0,
                    "memory_id": f"memskill:{idx}",
                    "metadata": metadata,
                }
            )
        return records

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for idx, item in enumerate(getattr(self._memory_bank, "memories", []) or []):
            text = _item_text(item)
            if not text:
                continue
            metadata = _item_metadata(item)
            records.append(
                {
                    "text": text,
                    "content": text,
                    "source": "memskill",
                    "score": 0.0,
                    "memory_id": f"memskill:{idx}",
                    "metadata": metadata,
                }
            )
        return records

    def diagnostics(self) -> dict[str, Any]:
        records = self.inspect_memory_records()
        metadata_chars = sum(
            len(str(record.get("metadata") or {})) for record in records
        )
        return {
            "saved_records": len(records),
            "storage_chars": (
                sum(len(str(record.get("text") or "")) for record in records)
                + metadata_chars
            ),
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
        self._add_memory(
            _interaction_text(interaction, self._last_person, lang=self.lang),
            {
                "record_type": "assistant_interaction",
                "record_person": self._last_person,
            },
        )

    def reset_memories(self) -> None:
        self._memory_bank.memories = []
        self._memory_bank.timestep = 0
        try:
            self._memory_bank._rebuild_index()
        except Exception:
            pass
        self._interactions.clear()
