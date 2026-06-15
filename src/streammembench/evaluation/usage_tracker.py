"""Provider-reported API usage capture for evaluation stages."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class UsageSnapshot:
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "api_calls": self.api_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "api_total_tokens": self.total_tokens,
        }


class UsageTracker:
    def __init__(self) -> None:
        self._lock = RLock()
        self._snapshot = UsageSnapshot()

    def start_call(self) -> None:
        with self._lock:
            self._snapshot = UsageSnapshot(
                api_calls=self._snapshot.api_calls + 1,
                input_tokens=self._snapshot.input_tokens,
                output_tokens=self._snapshot.output_tokens,
                total_tokens=self._snapshot.total_tokens,
            )

    def add_usage(self, usage: Any) -> None:
        input_tokens = _usage_value(usage, "prompt_tokens") or _usage_value(
            usage, "input_tokens"
        )
        output_tokens = _usage_value(usage, "completion_tokens") or _usage_value(
            usage, "output_tokens"
        )
        total_tokens = _usage_value(usage, "total_tokens") or input_tokens + output_tokens
        with self._lock:
            self._snapshot = UsageSnapshot(
                api_calls=self._snapshot.api_calls,
                input_tokens=self._snapshot.input_tokens + input_tokens,
                output_tokens=self._snapshot.output_tokens + output_tokens,
                total_tokens=self._snapshot.total_tokens + total_tokens,
            )

    def snapshot(self) -> UsageSnapshot:
        with self._lock:
            return self._snapshot

    def reset(self) -> None:
        with self._lock:
            self._snapshot = UsageSnapshot()


_TRACKER = UsageTracker()
_PATCHED = False


def _usage_value(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        value = usage.get(key, 0)
    else:
        value = getattr(usage, key, 0)
    return int(value or 0)


def _patch_client(client: Any) -> Any:
    if getattr(client, "_streammembench_usage_patched", False):
        return client
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        original_chat_create = client.chat.completions.create

        def patched_chat_create(*args: Any, **kwargs: Any) -> Any:
            _TRACKER.start_call()
            response = original_chat_create(*args, **kwargs)
            _TRACKER.add_usage(getattr(response, "usage", None))
            return response

        client.chat.completions.create = patched_chat_create
    if hasattr(client, "embeddings"):
        original_embeddings_create = client.embeddings.create

        def patched_embeddings_create(*args: Any, **kwargs: Any) -> Any:
            _TRACKER.start_call()
            response = original_embeddings_create(*args, **kwargs)
            _TRACKER.add_usage(getattr(response, "usage", None))
            return response

        client.embeddings.create = patched_embeddings_create
    try:
        client._streammembench_usage_patched = True
    except Exception:
        pass
    return client


def install_usage_tracking() -> None:
    """Patch OpenAI-compatible clients so evaluation can measure API usage externally."""

    global _PATCHED
    if _PATCHED:
        return
    try:
        import openai
    except ImportError:
        return

    original_openai = getattr(openai, "OpenAI", None)
    if original_openai is not None and not getattr(
        original_openai, "_streammembench_usage_class_patched", False
    ):

        class TrackedOpenAI(original_openai):  # type: ignore[misc, valid-type]
            _streammembench_usage_class_patched = True

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                _patch_client(self)

        openai.OpenAI = TrackedOpenAI

    _PATCHED = True


def reset_usage() -> None:
    _TRACKER.reset()


def usage_snapshot() -> dict[str, int]:
    return _TRACKER.snapshot().to_dict()


def usage_delta(before: dict[str, int] | None = None) -> dict[str, int]:
    before = before or {}
    after = usage_snapshot()
    return {
        "api_calls": after["api_calls"] - int(before.get("api_calls", 0) or 0),
        "input_tokens": after["input_tokens"] - int(before.get("input_tokens", 0) or 0),
        "output_tokens": after["output_tokens"] - int(before.get("output_tokens", 0) or 0),
        "total_tokens": after["total_tokens"] - int(before.get("total_tokens", 0) or 0),
        "api_total_tokens": after["api_total_tokens"]
        - int(before.get("api_total_tokens", 0) or 0),
    }


def zero_usage() -> dict[str, int]:
    return UsageSnapshot().to_dict()


def sum_usage(*items: dict[str, int] | None) -> dict[str, int]:
    total = zero_usage()
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in total:
            total[key] += int(item.get(key, 0) or 0)
    return total
