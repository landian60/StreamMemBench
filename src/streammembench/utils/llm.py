"""Small OpenAI-compatible LLM client used by construction and judging."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


class LLMUnavailableError(RuntimeError):
    """Raised when an LLM-backed benchmark stage is not configured."""


def _prompt_section_headers() -> list[str]:
    return [
        r"## 系统提示词",
        r"## System Prompt",
    ]


def _prompt_user_headers() -> list[str]:
    return [
        r"## 用户提示词模板",
        r"## User Prompt Template",
    ]


def prompt_sections(path: str | Path) -> tuple[str, str]:
    text = Path(path).read_text(encoding="utf-8")

    system_headers = "|".join(_prompt_section_headers())
    user_headers = "|".join(_prompt_user_headers())
    system_match = re.search(
        rf"({system_headers})\s*(.*?)(?=\n(?:{user_headers}))", text, re.DOTALL
    )
    user_match = re.search(
        rf"(?:{user_headers})\s*(.*)$", text, re.DOTALL
    )
    if not system_match or not user_match:
        raise ValueError(f"Prompt must contain system and user template sections: {path}")

    def clean(value: str) -> str:
        value = value.strip()
        match = re.fullmatch(r"```(?:text)?\s*(.*?)```", value, re.DOTALL)
        return match.group(1).strip() if match else value

    return clean(system_match.group(2)), clean(user_match.group(1))


def extract_json(value: str) -> Any:
    candidates = [value.strip()]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", value, re.DOTALL)
    )
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = value.find(opener), value.rfind(closer)
        if start >= 0 and end > start:
            candidates.append(value[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError("LLM response did not contain valid JSON")


class OpenAICompatibleLLM:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        settings = dict(self.config.get("llm", self.config))
        api_key = str(
            settings.get("api_key")
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if not api_key:
            raise LLMUnavailableError("LLM api_key is required for this benchmark stage.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMUnavailableError(
                "Install the 'llm' optional dependency to run LLM-backed stages."
            ) from exc
        response = OpenAI(
            api_key=api_key,
            base_url=str(
                settings.get("base_url")
                or os.environ.get("LLM_BASE_URL")
                or os.environ.get("DEEPSEEK_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.deepseek.com"
            ),
            timeout=float(settings.get("timeout_s", 180)),
        ).chat.completions.create(
            model=str(
                settings.get("model")
                or os.environ.get("LLM_MODEL")
                or os.environ.get("DEEPSEEK_MODEL")
                or "deepseek-v4-pro"
            ),
            messages=messages,
            temperature=temperature,
            max_tokens=int(max_tokens or settings.get("max_tokens", 8192)),
            extra_body={"thinking": {"type": "disabled"}},
        )
        if not response.choices:
            raise RuntimeError("LLM returned no choices.")
        usage = getattr(response, "usage", None)
        self.api_calls += 1
        self.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
        return str(response.choices[0].message.content or "").strip()

    def diagnostics(self) -> dict[str, int]:
        return {
            "api_calls": self.api_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
