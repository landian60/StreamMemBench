"""MemoryOS system entry point."""

from __future__ import annotations

import os
import shutil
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
    return dict(config.get("memory_systems", {}).get("memoryos", config.get("memoryos", {})))


def _safe_path_part(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value or ""))
    return safe.strip("._") or "run"


def _add_memoryos_path(config: dict[str, Any]) -> None:
    env_path = os.environ.get("STREAMMEMBENCH_MEMORYOS_PATH")
    configured_path = _settings(config).get("path")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    if configured_path:
        candidates.append(Path(str(configured_path)).expanduser())
    root = Path(__file__).resolve().parents[4] / "baselines" / "memoryos"
    candidates.extend(
        [
            root / "memoryos-pypi",
            root / "memoryos-playground",
            root / "memoryos-chromadb",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _llm_settings(settings: dict[str, Any]) -> dict[str, Any]:
    llm = dict(settings.get("llm", {}))
    return {
        "api_key": llm.get("api_key")
        or os.environ.get("MEMORY_LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
        "base_url": llm.get("base_url")
        or os.environ.get("MEMORY_LLM_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.deepseek.com",
        "model": llm.get("model")
        or os.environ.get("MEMORY_LLM_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or "deepseek-v4-pro",
    }


def _embedding_settings(settings: dict[str, Any]) -> dict[str, Any]:
    embedding = dict(settings.get("embedding", {}))
    env_model = os.environ.get("MEMORY_EMBEDDING_MODEL")
    configured_model = embedding.get("model")
    local_bge_m3 = Path("/tmp/spm_hf_snapshots/BAAI--bge-m3")
    if env_model:
        model = env_model
    elif configured_model and (
        str(configured_model) != "BAAI/bge-m3" or not local_bge_m3.exists()
    ):
        model = str(configured_model)
    elif local_bge_m3.exists():
        model = str(local_bge_m3)
    else:
        model = str(configured_model or "BAAI/bge-m3")
    return {
        "model": model,
        "kwargs": dict(embedding.get("kwargs", {})),
    }


_STRIP_PREFIXES = frozenset({"输入类型:", "Input type:"})


def _strip_input_contract(text: str) -> str:
    raw = str(text or "")
    sep = "\n\n"
    if any(raw.startswith(prefix) for prefix in _STRIP_PREFIXES) and sep in raw:
        return raw.split(sep, 1)[1].strip()
    return raw.strip()


_MEMORYOS_LABELS = {
    "zh": {
        "segment_type": "输入类型: segment",
        "segment_meaning": "含义: 过去已经发生的第一视角生活记录；记录人是经历者。",
        "segment_requirement": (
            "提取要求: 关注记录中的人物、事件、地点、偏好和事实；"
            "不要把输入说明或处理流程当成用户画像、主题或助手知识。"
        ),
        "episode_type": "输入类型: episode_interaction",
        "stage": "阶段",
        "stage_meaning": "含义",
        "episode_requirement": (
            "提取要求: 记录本次交互学到的任务经验；"
            "不要把未确认的假设任务场景直接当成长期用户事实。"
        ),
        "ack_recorded": "已记录这段第一视角情景记录。",
        "ack_generic": "已记录。",
        "ack_received": "收到。",
        "ack_interaction": "已记录这段交互。",
        "stage_descriptions": {
            "user_query": "用户任务请求，可能包含假设性场景；若后续有反馈或改进回答，以后续为准。",
            "first_answer": "助手首答；如果后续有用户反馈或改进回答，不要把被纠正内容当成事实。",
            "user_feedback": "用户对上一回答的确认或纠正，优先级高于首答。",
            "revised_answer": "助手根据用户反馈后的改进回答，可作为本次交互的最终经验。",
            "assistant_answer": "助手回答。",
        },
    },
    "en": {
        "segment_type": "Input type: segment",
        "segment_meaning": (
            "Meaning: a past first-person life record; the recorder is the experiencer."
        ),
        "segment_requirement": (
            "Extraction requirements: focus on people, events, locations, preferences, and "
            "facts in the record; do not treat input instructions or processing flow as "
            "user profile, topics, or assistant knowledge."
        ),
        "episode_type": "Input type: episode_interaction",
        "stage": "Stage",
        "stage_meaning": "Meaning",
        "episode_requirement": (
            "Extraction requirements: record the task experience learned from this "
            "interaction; do not treat unconfirmed hypothetical task scenarios as "
            "long-term user facts."
        ),
        "ack_recorded": "Recorded this first-person context record.",
        "ack_generic": "Recorded.",
        "ack_received": "Received.",
        "ack_interaction": "Recorded this interaction.",
        "stage_descriptions": {
            "user_query": (
                "User task request, may include hypothetical scenarios; if subsequent "
                "feedback or revised answer exists, the later version takes precedence."
            ),
            "first_answer": (
                "Assistant's first answer; if subsequent user feedback or revised answer "
                "exists, do not treat corrected content as fact."
            ),
            "user_feedback": (
                "User's confirmation or correction of the previous answer; higher priority "
                "than the first answer."
            ),
            "revised_answer": (
                "Assistant's improved answer after user feedback; may serve as the final "
                "experience for this interaction."
            ),
            "assistant_answer": "Assistant answer.",
        },
    },
}

_MEMORYOS_STR = {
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


def _labels(lang: str) -> dict[str, Any]:
    return _MEMORYOS_LABELS.get(lang, _MEMORYOS_LABELS["en"])


def _segment_user_input(content: str, lang: str = "zh") -> str:
    L = _labels(lang)
    return (
        f"{L['segment_type']}\n"
        f"{L['segment_meaning']}\n"
        f"{L['segment_requirement']}\n\n"
        f"{content}"
    )


def _episode_text(stage: str, content: str, lang: str = "zh") -> str:
    content = content.strip()
    if not content:
        return ""
    L = _labels(lang)
    descriptions = L["stage_descriptions"]
    return (
        f"{L['episode_type']}\n"
        f"{L['stage']}: {stage}\n"
        f"{L['stage_meaning']}: {descriptions.get(stage, 'A message in an assistant interaction.')}\n"
        f"{L['episode_requirement']}\n\n"
        f"{content}"
    )


def _record_text_from_dict(data: dict[str, Any]) -> str:
    for key in ("content", "memory", "summary", "episode", "user_input", "agent_response"):
        value = data.get(key)
        if value:
            return _strip_input_contract(str(value))
    return ""


def _text_chars(data: Any, parent_key: str = "") -> int:
    key = parent_key.lower()
    if "embedding" in key:
        return 0
    if isinstance(data, str):
        return len(data)
    if isinstance(data, list):
        return sum(_text_chars(item, parent_key) for item in data)
    if isinstance(data, dict):
        total = 0
        for child_key, value in data.items():
            child_key_l = str(child_key).lower()
            if child_key_l in {
                "id",
                "page_id",
                "timestamp",
                "last_visit_time",
                "access_count_lfu",
                "n_visit",
                "r_recency",
                "h_segment",
                "preloaded",
                "analyzed",
            }:
                continue
            total += _text_chars(value, child_key_l)
        return total
    return 0


class MemoryOSSystem(MemorySystem):
    system_name = "memoryos"
    supports_saved_record_inspection = True
    supports_usage_metrics = True

    def __init__(self, run_id: str, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_id=run_id, config=config)
        self._settings = _settings(self.config)
        self._user_id = str(self._settings.get("user_id", "streammembench"))
        self._last_person = "User"
        self._interactions: list[Interaction] = []
        self._data_path = self._state_dir()
        _add_memoryos_path(self.config)
        try:
            from memoryos import Memoryos
        except Exception as exc:
            raise MemorySystemUnavailableError(
                "memoryos is registered but is not ready to run. Install the MemoryOS "
                "dependencies in the active Python environment or run with the local "
                "MemoryOS environment, then set STREAMMEMBENCH_MEMORYOS_PATH if needed. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc
        self._memoryos_cls = Memoryos
        self._patch_embedding_backend()
        self._memoryos = self._create_memoryos()

    def _patch_embedding_backend(self) -> None:
        """Use SentenceTransformer for bge-m3 to avoid FlagEmbedding/transformers skew."""
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except Exception:
            return

        model_cache: dict[tuple[str, tuple[tuple[str, Any], ...]], Any] = {}
        embedding_cache: dict[tuple[str, int], Any] = {}

        def patched_get_embedding(
            text: str,
            model_name: str = "BAAI/bge-m3",
            use_cache: bool = True,
            **kwargs: Any,
        ) -> Any:
            raw_model_name = str(model_name)
            if "bge-m3" not in raw_model_name.lower():
                original = getattr(patched_get_embedding, "_original", None)
                if callable(original):
                    return original(text, model_name=model_name, use_cache=use_cache, **kwargs)
                raise RuntimeError("MemoryOS original embedding backend is unavailable.")
            local_bge_m3 = Path("/tmp/spm_hf_snapshots/BAAI--bge-m3")
            resolved_model = str(local_bge_m3) if local_bge_m3.exists() else raw_model_name
            cache_key = (resolved_model, hash(text))
            if use_cache and cache_key in embedding_cache:
                return embedding_cache[cache_key]
            init_kwargs = {
                key: value
                for key, value in kwargs.items()
                if key
                in {
                    "device",
                    "prompts",
                    "default_prompt_name",
                    "similarity_fn_name",
                    "cache_folder",
                    "trust_remote_code",
                    "revision",
                    "local_files_only",
                }
            }
            model_key = (
                resolved_model,
                tuple(sorted((key, repr(value)) for key, value in init_kwargs.items())),
            )
            if model_key not in model_cache:
                model_cache[model_key] = SentenceTransformer(resolved_model, **init_kwargs)
            encoded = model_cache[model_key].encode(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )[0]
            embedding = np.asarray(encoded, dtype=np.float32)
            if use_cache:
                embedding_cache[cache_key] = embedding
            return embedding

        for module_name in ("utils", "mid_term", "long_term"):
            module = sys.modules.get(module_name)
            if module is None or not hasattr(module, "get_embedding"):
                continue
            original = module.__dict__["get_embedding"]
            if not hasattr(patched_get_embedding, "_original"):
                patched_get_embedding._original = original  # type: ignore[attr-defined]
            module.__dict__["get_embedding"] = patched_get_embedding

    def _state_dir(self) -> Path:
        state_root = Path(
            str(self._settings.get("state_dir", "results/memory_state/memoryos"))
        ).expanduser()
        return state_root / _safe_path_part(self.run_id)

    def _raise_runtime_error(self, operation: str, exc: Exception) -> NoReturn:
        raise MemorySystemUnavailableError(
            f"memoryos is registered but is not ready to run. MemoryOS failed during "
            f"{operation}. Check configs/memory_systems/memoryos.yaml and the active "
            f"Python environment. Original error: {type(exc).__name__}: {exc}"
        ) from exc

    def _create_memoryos(self) -> Any:
        llm = _llm_settings(self._settings)
        embedding = _embedding_settings(self._settings)
        try:
            self._data_path.mkdir(parents=True, exist_ok=True)
            return self._memoryos_cls(
                user_id=self._user_id,
                openai_api_key=llm["api_key"],
                data_storage_path=str(self._data_path),
                openai_base_url=llm["base_url"],
                llm_model=llm["model"],
                embedding_model_name=embedding["model"],
                embedding_model_kwargs=embedding["kwargs"],
            )
        except Exception as exc:
            self._raise_runtime_error("initialization", exc)

    def _flush_short_term(self) -> dict[str, Any]:
        short_term = getattr(self._memoryos, "short_term_memory", None)
        updater = getattr(self._memoryos, "updater", None)
        if short_term is None or updater is None:
            return {}
        before_size = self._short_term_size()
        if before_size <= 0:
            return {
                "memoryos_forced_flush": False,
                "memoryos_short_term_before_flush": before_size,
                "memoryos_short_term_after_flush": before_size,
            }
        original_capacity = getattr(short_term, "max_capacity", None)
        flushed = False
        try:
            if original_capacity is not None:
                short_term.max_capacity = 1
            updater.process_short_term_to_mid_term()
            flushed = self._short_term_size() < before_size
            trigger = getattr(
                self._memoryos,
                "_trigger_profile_and_knowledge_update_if_needed",
                None,
            )
            if callable(trigger):
                trigger()
        except Exception:
            pass
        finally:
            if original_capacity is not None:
                short_term.max_capacity = original_capacity
        return {
            "memoryos_forced_flush": flushed,
            "memoryos_short_term_before_flush": before_size,
            "memoryos_short_term_after_flush": self._short_term_size(),
        }

    def _short_term_size(self) -> int:
        try:
            short_term = getattr(self._memoryos, "short_term_memory", None)
            if short_term is None:
                return 0
            if hasattr(short_term, "get_all"):
                return len(short_term.get_all())
            return len(getattr(short_term, "memory", []) or [])
        except Exception:
            return 0

    def add_stream_to_memory(self, segment: StreamSegment | dict[str, Any]) -> None:
        stream_segment = (
            StreamSegment.from_dict(segment) if isinstance(segment, dict) else segment
        )
        self._last_person = _record_person(stream_segment.participant)
        try:
            self._memoryos.add_memory(
                _segment_user_input(_stream_record_text(stream_segment, lang=self.lang), lang=self.lang),
                _labels(self.lang)["ack_recorded"],
                meta_data={
                    "record_type": "first_person_context_record",
                    "record_person": self._last_person,
                    "day": stream_segment.day,
                    "segment_id": stream_segment.segment_id,
                    "time_range": stream_segment.time_range,
                },
            )
            self._last_flush_metrics = self._flush_short_term()
        except Exception as exc:
            self._raise_runtime_error("stream ingestion", exc)

    def _short_term_records(self, top_k: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        short_term = getattr(self._memoryos, "short_term_memory", None)
        if short_term is None or not hasattr(short_term, "get_all"):
            return records
        for idx, qa_pair in enumerate(list(short_term.get_all())[-top_k:]):
            if not isinstance(qa_pair, dict):
                continue
            text = _strip_input_contract(str(qa_pair.get("user_input", "")))
            response = _strip_input_contract(str(qa_pair.get("agent_response", "")))
            L = _labels(self.lang)
            if response and response not in {L["ack_recorded"], L["ack_generic"], L["ack_received"]}:
                text = f"{text}\nAI: {response}" if text else response
            if text:
                records.append(
                    {
                        "text": text,
                        "source": "memoryos_short_term",
                        "score": 0.0,
                        "metadata": {
                            "memory_layer": "short_term",
                            "timestamp": qa_pair.get("timestamp", ""),
                            "index": idx,
                        },
                    }
                )
        return records

    def _retrieved_records(self, query: str, top_k: int) -> list[dict[str, Any]]:
        retriever = getattr(self._memoryos, "retriever", None)
        if retriever is None:
            return []
        try:
            retrieved = retriever.retrieve_context(
                user_query=query,
                user_id=self._user_id,
                top_k_sessions=top_k,
                top_k_knowledge=top_k,
            )
        except Exception:
            return []
        if not isinstance(retrieved, dict):
            return []
        records: list[dict[str, Any]] = []
        for page in retrieved.get("retrieved_pages", [])[:top_k]:
            if not isinstance(page, dict):
                continue
            text = _record_text_from_dict(page)
            if text:
                records.append(
                    {
                        "text": text,
                        "source": "memoryos_mid_term",
                        "score": 0.0,
                        "metadata": {
                            "memory_layer": "mid_term",
                            "timestamp": page.get("timestamp", ""),
                            "page_id": page.get("page_id", ""),
                            "keywords": page.get("page_keywords", []),
                        },
                    }
                )
        for key, source in (
            ("retrieved_user_knowledge", "memoryos_user_knowledge"),
            ("retrieved_assistant_knowledge", "memoryos_assistant_knowledge"),
        ):
            for entry in retrieved.get(key, [])[:top_k]:
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("knowledge", "")).strip()
                if text:
                    records.append(
                        {
                            "text": text,
                            "source": source,
                            "score": 0.0,
                            "metadata": {
                                "memory_layer": "long_term",
                                "timestamp": entry.get("timestamp", ""),
                            },
                        }
                    )
        return records

    def _profile_record(self) -> list[dict[str, Any]]:
        try:
            profile = self._memoryos.get_user_profile_summary()
        except Exception:
            return []
        text = str(profile or "").strip()
        if not text or text.lower() in {"none", "no detailed profile available yet."}:
            return []
        return [
            {
                "text": text,
                "source": "memoryos_user_profile",
                "score": 0.0,
                "metadata": {"memory_layer": "long_term", "memory_type": "profile"},
            }
        ]

    def _json_values(self) -> list[Any]:
        values: list[Any] = []
        for root, _dirs, files in os.walk(self._data_path):
            for filename in files:
                if not filename.endswith(".json"):
                    continue
                try:
                    import json

                    with open(Path(root) / filename, encoding="utf-8") as handle:
                        values.append(json.load(handle))
                except Exception:
                    pass
        return values

    def _memory_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        short_term = getattr(self._memoryos, "short_term_memory", None)
        if short_term is not None and hasattr(short_term, "get_all"):
            for idx, qa_pair in enumerate(short_term.get_all()):
                if not isinstance(qa_pair, dict):
                    continue
                text = _strip_input_contract(str(qa_pair.get("user_input", "")))
                response = _strip_input_contract(str(qa_pair.get("agent_response", "")))
                record = {
                    "text": text,
                    "content": text,
                    "source": "memoryos_short_term",
                    "memory_type": "memoryos_short_term_qa",
                    "score": 0.0,
                    "metadata": {
                        "memory_layer": "short_term",
                        "timestamp": qa_pair.get("timestamp", ""),
                        "index": idx,
                    },
                }
                if response:
                    record["response"] = response
                if text or response:
                    records.append(record)

        mid_term = getattr(self._memoryos, "mid_term_memory", None)
        sessions = getattr(mid_term, "sessions", {}) if mid_term is not None else {}
        if isinstance(sessions, dict):
            for session_id, session in sessions.items():
                if not isinstance(session, dict):
                    continue
                summary = str(session.get("summary", "") or "")
                if summary:
                    records.append(
                        {
                            "text": summary,
                            "content": summary,
                            "source": "memoryos_mid_term",
                            "memory_type": "memoryos_mid_term_session",
                            "score": 0.0,
                            "metadata": {
                                "memory_layer": "mid_term",
                                "session_id": str(session.get("id") or session_id),
                                "summary_keywords": session.get("summary_keywords", []),
                                "num_pages": len(session.get("details", []) or []),
                            },
                        }
                    )
                for page_idx, page in enumerate(session.get("details", []) or []):
                    if not isinstance(page, dict):
                        continue
                    text = self._format_memoryos_page(page)
                    if text:
                        records.append(
                            {
                                "text": text,
                                "content": text,
                                "source": "memoryos_mid_term",
                                "memory_type": "memoryos_mid_term_page",
                                "score": 0.0,
                                "metadata": {
                                    "memory_layer": "mid_term",
                                    "session_id": str(session.get("id") or session_id),
                                    "page_id": page.get("page_id", f"{session_id}:page:{page_idx}"),
                                    "timestamp": page.get("timestamp", ""),
                                    "keywords": page.get("page_keywords", []),
                                },
                            }
                        )

        for owner, long_term in (
            ("user", getattr(self._memoryos, "user_long_term_memory", None)),
            ("assistant", getattr(self._memoryos, "assistant_long_term_memory", None)),
        ):
            if long_term is None:
                continue
            profiles = getattr(long_term, "user_profiles", {})
            if isinstance(profiles, dict):
                for user_id, profile in profiles.items():
                    if isinstance(profile, dict) and profile.get("data"):
                        text = str(profile.get("data", ""))
                        records.append(
                            {
                                "text": text,
                                "content": text,
                                "source": f"memoryos_{owner}_profile",
                                "memory_type": "memoryos_long_term_profile",
                                "score": 0.0,
                                "metadata": {
                                    "memory_layer": "long_term",
                                    "user_id": str(user_id),
                                    "last_updated": profile.get("last_updated", ""),
                                },
                            }
                        )
            for attr, source in (
                ("knowledge_base", "memoryos_user_knowledge"),
                ("assistant_knowledge", "memoryos_assistant_knowledge"),
            ):
                for item in list(getattr(long_term, attr, []) or []):
                    if isinstance(item, dict) and item.get("knowledge"):
                        text = str(item.get("knowledge", ""))
                        records.append(
                            {
                                "text": text,
                                "content": text,
                                "source": source,
                                "memory_type": source,
                                "score": 0.0,
                                "metadata": {
                                    "memory_layer": "long_term",
                                    "timestamp": item.get("timestamp", ""),
                                },
                            }
                        )
        return records

    def _format_memoryos_page(self, page: dict[str, Any]) -> str:
        L = _labels(self.lang)
        parts: list[str] = []
        meta = str(page.get("meta_info") or "").strip()
        if meta and meta.lower() != "none":
            parts.append(f"meta={meta}")
        user_input = _strip_input_contract(str(page.get("user_input") or ""))
        if user_input:
            parts.append(f"record={user_input}")
        agent_response = _strip_input_contract(str(page.get("agent_response") or ""))
        if agent_response and agent_response not in {
            L["ack_recorded"],
            L["ack_generic"],
            L["ack_received"],
        }:
            parts.append(f"assistant={agent_response}")
        keywords = page.get("page_keywords")
        if keywords:
            parts.append(f"keywords={keywords}")
        return "；".join(parts)

    def retrieve_memory(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        k = max(1, int(top_k or 10))
        records = self._short_term_records(k)
        records.extend(self._retrieved_records(query, k))
        records.extend(self._profile_record())
        if not records:
            records.extend(self._memory_records())
        return records[:k]

    def inspect_memory_records(self) -> list[dict[str, Any]]:
        return self._memory_records()

    def diagnostics(self) -> dict[str, Any]:
        records = self.inspect_memory_records()
        return {
            "saved_records": len(records),
            "storage_chars": sum(_text_chars(value) for value in self._json_values()),
            **getattr(self, "_last_flush_metrics", {}),
        }

    def generate_response(self, user_request: str) -> str:
        records = self.retrieve_memory(user_request, top_k=self.retrieval_top_k)
        context = "\n".join(f"- {record['text']}" for record in records if record.get("text"))
        s = _MEMORYOS_STR.get(self.lang, _MEMORYOS_STR["en"])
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
        s = _MEMORYOS_STR.get(self.lang, _MEMORYOS_STR["en"])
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

    def _store_interaction_messages(self, interaction: Interaction) -> None:
        L = _labels(self.lang)
        messages = [
            {"role": "user", "content": interaction.user_request},
            {"role": "assistant", "content": interaction.answer},
        ]
        if interaction.feedback:
            messages.append({"role": "user", "content": interaction.feedback})
        if interaction.revised_answer:
            messages.append({"role": "assistant", "content": interaction.revised_answer})

        pending_user: str | None = None
        user_turns = 0
        assistant_turns = 0
        for message in messages:
            role = message["role"]
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                if pending_user:
                    self._memoryos.add_memory(pending_user, L["ack_generic"])
                stage = "user_query" if user_turns == 0 else "user_feedback"
                pending_user = _episode_text(stage, content, lang=self.lang)
                user_turns += 1
            else:
                stage = "first_answer" if assistant_turns == 0 else "revised_answer"
                response = _episode_text(stage, content, lang=self.lang)
                if pending_user:
                    self._memoryos.add_memory(pending_user, response)
                    pending_user = None
                else:
                    self._memoryos.add_memory(
                        _episode_text("assistant_answer", "AI Answer", lang=self.lang),
                        response,
                    )
                assistant_turns += 1
        if pending_user:
            self._memoryos.add_memory(pending_user, L["ack_interaction"])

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
            self._store_interaction_messages(interaction)
        except Exception:
            try:
                L = _labels(self.lang)
                self._memoryos.add_memory(
                    _episode_text("user_query", _interaction_text(interaction, self._last_person, lang=self.lang), lang=self.lang),
                    L["ack_interaction"],
                )
            except Exception as exc:
                self._raise_runtime_error("interaction storage", exc)

    def save_memories(self) -> None:
        for attr in (
            "short_term_memory",
            "mid_term_memory",
            "user_long_term_memory",
            "assistant_long_term_memory",
        ):
            memory = getattr(self._memoryos, attr, None)
            save = getattr(memory, "save", None)
            if callable(save):
                save()

    def reset_memories(self) -> None:
        self._interactions.clear()
        shutil.rmtree(self._data_path, ignore_errors=True)
        self._memoryos = self._create_memoryos()
