"""Configuration loading helpers."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a benchmark configuration is invalid."""


_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


@dataclass(frozen=True)
class StreamMemBenchConfig:
    """Loaded benchmark configuration with project-relative path resolution."""

    data: dict[str, Any]
    path: Path | None = None
    project_root: Path | None = None

    def get(self, dotted_key: str, default: Any = None) -> Any:
        value: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value

    def require(self, dotted_key: str) -> Any:
        value = self.get(dotted_key)
        if value is None:
            raise ConfigError(f"Missing required config key: {dotted_key}")
        return value

    def resolve_path(self, dotted_key: str, default: str | Path | None = None) -> Path:
        raw_value = self.get(dotted_key, default)
        if raw_value is None:
            raise ConfigError(f"Missing path config key: {dotted_key}")
        path = Path(raw_value)
        if path.is_absolute():
            return path
        root = self.project_root or Path.cwd()
        return root / path


def find_project_root(start: Path) -> Path:
    """Find the nearest parent containing pyproject.toml or return the start directory."""

    current = start.resolve()
    if current.is_file():
        current = current.parent
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return current


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].lstrip()
    key, value = stripped.split("=", 1)
    key = key.strip()
    if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return None
    value = value.strip()
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        value = value[1:-1]
    else:
        value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
    return key, value


def load_env_file(path: str | Path, *, override: bool = False) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a dotenv file into os.environ."""

    env_path = Path(path)
    if not env_path.exists():
        return {}
    loaded: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _expand_env_refs(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(2)
            current = os.environ.get(name)
            if current:
                return current
            return default or ""

        return _ENV_REF_RE.sub(replace, value)
    if isinstance(value, list):
        return [_expand_env_refs(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env_refs(item) for key, item in value.items()}
    return value


def merge_config_data(*payloads: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge config mappings, with later payloads overriding earlier ones."""

    merged: dict[str, Any] = {}
    for payload in payloads:
        for key, value in payload.items():
            existing = merged.get(key)
            if isinstance(existing, dict) and isinstance(value, Mapping):
                merged[key] = merge_config_data(existing, value)
            elif isinstance(value, Mapping):
                merged[key] = merge_config_data(value)
            else:
                merged[key] = value
    return merged


def load_config(path: str | Path) -> StreamMemBenchConfig:
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")
    project_root = find_project_root(config_path)
    load_env_file(project_root / ".env")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise ConfigError("PyYAML is required to read YAML configs.") from exc

    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ConfigError(f"Config root must be a mapping: {config_path}")
    return StreamMemBenchConfig(
        data=_expand_env_refs(payload),
        path=config_path,
        project_root=project_root,
    )
