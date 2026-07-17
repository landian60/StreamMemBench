"""MemOS system entry point."""

from __future__ import annotations

import os
import sys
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
    return dict(config.get("memory_systems", {}).get("memos", config.get("memos", {})))


def _add_memos_path(config: dict[str, Any]) -> None:
    env_path = os.environ.get("STREAMMEMBENCH_MEMOS_PATH")
    configured_path = _settings(config).get("path")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if configured_path:
        candidates.append(Path(str(configured_path)).expanduser())
    candidates.append(Path(__file__).resolve().parents[4] / "baselines" / "memos" / "src")

    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _llm_settings(settings: dict[str, Any]) -> dict[str, Any]:
    llm = dict(settings.get("llm", {}))
    return {
        "model_name_or_path": llm.get("model")
        or os.environ.get("MEMORY_LLM_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or "deepseek-v4-pro",
        "temperature": float(llm.get("temperature", 0.8)),
        "max_tokens": int(llm.get("max_tokens", 8192)),
        "top_p": float(llm.get("top_p", 0.9)),
        "top_k": int(llm.get("top_k", 50)),
        "remove_think_prefix": True,
        "api_key": llm.get("api_key")
        or os.environ.get("MEMORY_LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
        "api_base": llm.get("base_url")
        or os.environ.get("MEMORY_LLM_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.deepseek.com",
    }


def _embedding_settings(settings: dict[str, Any]) -> dict[str, Any]:
    embedding = dict(settings.get("embedding", {}))
    return {
        "model_name_or_path": embedding.get("model")
        or os.environ.get("MEMORY_EMBEDDING_MODEL")
        or "BAAI/bge-m3",
        "embedding_dims": int(embedding.get("dims", 1024)),
    }


def _memory_item_text(memory: Any) -> str:
    if isinstance(memory, dict):
        for key in ("memory", "content", "text", "summary"):
            if memory.get(key):
                return str(memory[key])
        return str(memory)
    for attr in ("memory", "content", "text", "summary"):
        value = getattr(memory, attr, None)
        if value:
            return str(value)
    return str(memory)


def _memory_item_metadata(memory: Any) -> dict[str, Any]:
    if isinstance(memory, dict):
        metadata = (
            dict(memory.get("metadata", {}))
            if isinstance(memory.get("metadata"), dict)
            else {}
        )
        for key in ("id", "source", "tags", "time", "type"):
            if memory.get(key) not in (None, "", [], {}):
                metadata[key] = memory[key]
        return metadata
    metadata = getattr(memory, "metadata", None)
    if isinstance(metadata, dict):
        return dict(metadata)
    out = {}
    for attr in ("id", "tags", "time", "type"):
        value = getattr(memory, attr, None)
        if value not in (None, "", [], {}):
            out[attr] = value
    return out


_STR = {
    "zh": {
        "first_person_tag": "第一视角情景记录",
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
        "user_says": "{person} 对 AI 说",
        "ai_answer": "AI 回答",
        "user_feedback": "{person} 反馈",
        "ai_revised": "AI 改进回答",
    },
    "en": {
        "first_person_tag": "First-Person Context Record",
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
        "user_says": "{person} says to AI",
        "ai_answer": "AI Answer",
        "user_feedback": "{person} Feedback",
        "ai_revised": "AI Revised Answer",
    },
}


class MemOSSystem(MemorySystem):
    system_name = "memos"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        settings = _settings(self.config)
        _add_memos_path(self.config)
        try:
            from memos import MOS
            from memos.configs.mem_cube import GeneralMemCubeConfig
            from memos.configs.mem_os import MOSConfig
            from memos.mem_cube.general import GeneralMemCube
        except Exception as exc:
            raise MemorySystemUnavailableError(
                "memos is registered but is not ready to run. Install the MemOS "
                "dependencies in the active Python environment or run with the local "
                "MemOS environment, then set STREAMMEMBENCH_MEMOS_PATH if needed. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        self._user_id = str(settings.get("user_id", "streammembench"))
        self._last_person = "User"
        self._interactions: list[Interaction] = []
        llm_config = _llm_settings(settings)
        embedding_config = _embedding_settings(settings)

        try:
            mos_config = MOSConfig(
                user_id=self._user_id,
                chat_model={"backend": "openai", "config": llm_config},
                mem_reader={
                    "backend": "simple_struct",
                    "config": {
                        "llm": {"backend": "openai", "config": llm_config},
                        "embedder": {
                            "backend": "sentence_transformer",
                            "config": embedding_config,
                        },
                        "chunker": {
                            "backend": "sentence",
                            "config": {
                                "tokenizer_or_token_counter": "gpt2",
                                "chunk_size": int(settings.get("chunk_size", 512)),
                                "chunk_overlap": int(settings.get("chunk_overlap", 128)),
                                "min_sentences_per_chunk": 1,
                            },
                        },
                    },
                },
                enable_textual_memory=True,
                top_k=int(settings.get("top_k", 10)),
                max_turns_window=int(settings.get("max_turns_window", 20)),
            )
            cube_config = GeneralMemCubeConfig.model_validate(
                {
                    "user_id": self._user_id,
                    "cube_id": str(settings.get("cube_id", f"{self._user_id}_default_cube")),
                    "text_mem": {
                        "backend": "naive_text",
                        "config": {
                            "extractor_llm": {"backend": "openai", "config": llm_config},
                        },
                    },
                    "act_mem": {},
                    "para_mem": {},
                }
            )
            self._mos = MOS(mos_config)
            self._mos.register_mem_cube(GeneralMemCube(cube_config))
        except Exception as exc:
            self._raise_runtime_error("initialization", exc)

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        raise MemorySystemUnavailableError(
            f"memos is registered but is not ready to run. MemOS failed during "
            f"{operation}. Check configs/memory_systems/memos.yaml and the active "
            f"Python environment. Original error: {type(exc).__name__}: {exc}"
        ) from exc

    def _default_cube_id(self) -> str | None:
        try:
            cubes = self._mos.user_manager.get_user_cubes(self._user_id)
            if cubes:
                return str(cubes[0].cube_id)
        except Exception:
            pass
        try:
            return str(next(iter(self._mos.mem_cubes.keys())))
        except Exception:
            return None

    def _add_segment_messages(self, messages: list[dict[str, str]]) -> None:
        cube_id = self._default_cube_id()
        mem_reader = getattr(self._mos, "mem_reader", None)
        if not cube_id or mem_reader is None:
            self._mos.add(messages=messages, user_id=self._user_id)
            return
        session_id = getattr(self._mos, "session_id", None) or f"{self.run_id}_session"
        memories_by_scene = mem_reader.get_memory(
            [messages],
            type="chat",
            info={
                "user_id": self._user_id,
                "session_id": session_id,
                "custom_tags": [_STR.get(self.lang, _STR["en"])["first_person_tag"]],
            },
            mode="fine",
        )
        memories = [memory for scene in memories_by_scene for memory in scene]
        if memories:
            self._mos.mem_cubes[cube_id].text_mem.add(memories)

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        messages = [{"role": "user", "content": _stream_record_text(stream_segment, lang=self.lang)}]
        try:
            self._add_segment_messages(messages)
        except Exception as exc:
            self._raise_runtime_error("stream ingestion", exc)

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        try:
            result = self._mos.search(
                query,
                user_id=self._user_id,
                top_k=max(1, int(top_k or 10)),
                mode="fast",
            )
        except Exception as exc:
            self._raise_runtime_error("retrieval", exc)
        text_mems = result.get("text_mem", []) if isinstance(result, dict) else []
        records: list[dict[str, Any]] = []
        for block in text_mems:
            memories = block.get("memories", []) if isinstance(block, dict) else []
            for memory in memories:
                text = _memory_item_text(memory)
                records.append(
                    {
                        "text": text,
                        "content": text,
                        "source": "memos",
                        "score": 0.0,
                        "metadata": _memory_item_metadata(memory),
                    }
                )
                if len(records) >= top_k:
                    return records
        return records

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        try:
            result = self._mos.get_all(user_id=self._user_id)
            text_mems = result.get("text_mem", []) if isinstance(result, dict) else []
            for block in text_mems:
                memories = block.get("memories", []) if isinstance(block, dict) else []
                for memory in memories:
                    text = _memory_item_text(memory)
                    if text:
                        records.append(
                            {
                                "text": text,
                                "content": text,
                                "source": "memos",
                                "score": 0.0,
                                "metadata": _memory_item_metadata(memory),
                            }
                        )
            if records:
                return records
        except Exception:
            pass

        for cube_id, cube in getattr(self._mos, "mem_cubes", {}).items():
            text_mem = getattr(cube, "text_mem", None)
            memories = getattr(text_mem, "memories", []) if text_mem is not None else []
            for memory in memories or []:
                text = _memory_item_text(memory)
                if text:
                    metadata = _memory_item_metadata(memory)
                    metadata.setdefault("cube_id", str(cube_id))
                    records.append(
                        {
                            "text": text,
                            "content": text,
                            "source": "memos",
                            "score": 0.0,
                            "metadata": metadata,
                        }
                    )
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
        records = self.retrieve_memory(user_request, top_k=self.retrieval_top_k)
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
        s = _STR.get(self.lang, _STR["en"])
        messages = [
            {
                "role": "user",
                "content": f"{s['user_says'].format(person=self._last_person)}: {interaction.user_request}",
            },
            {"role": "assistant", "content": f"{s['ai_answer']}: {interaction.answer}"},
        ]
        if interaction.feedback:
            messages.append(
                {"role": "user", "content": f"{s['user_feedback'].format(person=self._last_person)}: {interaction.feedback}"}
            )
        if interaction.revised_answer:
            messages.append(
                {"role": "assistant", "content": f"{s['ai_revised']}: {interaction.revised_answer}"}
            )
        try:
            self._mos.add(messages=messages, user_id=self._user_id)
        except Exception:
            try:
                self._add_segment_messages(
                    [{"role": "user", "content": _interaction_text(interaction, self._last_person, lang=self.lang)}]
                )
            except Exception as exc:
                self._raise_runtime_error("interaction storage", exc)

    def reset_memories(self) -> None:
        try:
            for cube in getattr(self._mos, "mem_cubes", {}).values():
                text_mem = getattr(cube, "text_mem", None)
                if text_mem is not None and hasattr(text_mem, "memories"):
                    text_mem.memories = []
        except Exception:
            pass
        self._interactions.clear()
