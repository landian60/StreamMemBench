"""Aggregate evaluation result files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from streammembench.schemas.result import EvaluationResult, MetricSummary
from streammembench.utils.io import read_json, read_jsonl


def load_result_file(path: str | Path) -> list[EvaluationResult]:
    result_path = Path(path)
    if result_path.suffix == ".jsonl":
        records = read_jsonl(result_path)
    elif result_path.suffix == ".json":
        payload = read_json(result_path)
        if isinstance(payload, list):
            records = payload
        else:
            records = payload.get("results", [])
    else:
        return []
    return [EvaluationResult.from_dict(record) for record in records]


def aggregate_result_files(results_dir: str | Path) -> MetricSummary:
    directory = Path(results_dir)
    if not directory.exists():
        return MetricSummary.empty()
    results: list[EvaluationResult] = []
    for path in sorted(directory.rglob("*")):
        if ".diagnostics." in path.name:
            continue
        if path.suffix in {".json", ".jsonl"}:
            try:
                results.extend(load_result_file(path))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    return MetricSummary.from_results(results)


@dataclass(frozen=True)
class EfficiencySummary:
    count: int
    ingestion_time_s: float
    initial_answer_time_s: float
    memory_system_api_calls: int
    memory_system_total_tokens: int
    judge_api_calls: int
    judge_total_tokens: int
    pipeline_api_calls: int
    pipeline_total_tokens: int
    saved_records_final: int
    storage_chars_final: int
    interactions_final: int

    @classmethod
    def empty(cls) -> EfficiencySummary:
        return cls(
            count=0,
            ingestion_time_s=0.0,
            initial_answer_time_s=0.0,
            memory_system_api_calls=0,
            memory_system_total_tokens=0,
            judge_api_calls=0,
            judge_total_tokens=0,
            pipeline_api_calls=0,
            pipeline_total_tokens=0,
            saved_records_final=0,
            storage_chars_final=0,
            interactions_final=0,
        )

    def to_dict(self) -> dict[str, Any]:
        avg_ingestion = self.ingestion_time_s / self.count if self.count else 0.0
        avg_initial_answer = self.initial_answer_time_s / self.count if self.count else 0.0
        return {
            "count": self.count,
            "ingestion_time_s": round(self.ingestion_time_s, 6),
            "avg_ingestion_time_s": round(avg_ingestion, 6),
            "initial_answer_time_s": round(self.initial_answer_time_s, 6),
            "avg_initial_answer_time_s": round(avg_initial_answer, 6),
            "memory_system_api_calls": self.memory_system_api_calls,
            "memory_system_total_tokens": self.memory_system_total_tokens,
            "judge_api_calls": self.judge_api_calls,
            "judge_total_tokens": self.judge_total_tokens,
            "pipeline_api_calls": self.pipeline_api_calls,
            "pipeline_total_tokens": self.pipeline_total_tokens,
            "saved_records_final": self.saved_records_final,
            "storage_chars_final": self.storage_chars_final,
            "interactions_final": self.interactions_final,
        }


def _int_metric(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key, 0)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return 0


def aggregate_efficiency_files(results_dir: str | Path) -> EfficiencySummary:
    directory = Path(results_dir)
    if not directory.exists():
        return EfficiencySummary.empty()
    count = 0
    ingestion_time_s = 0.0
    initial_answer_time_s = 0.0
    memory_system_api_calls = 0
    memory_system_total_tokens = 0
    judge_api_calls = 0
    judge_total_tokens = 0
    pipeline_api_calls = 0
    pipeline_total_tokens = 0
    saved_records_final = 0
    storage_chars_final = 0
    interactions_final = 0
    for path in sorted(directory.rglob("*.diagnostics.jsonl")):
        try:
            records = read_jsonl(path)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        for record in records:
            metadata = record.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            count += 1
            ingestion = metadata.get("ingestion", {})
            if isinstance(ingestion, dict):
                ingestion_time_s += float(ingestion.get("time_s", 0.0) or 0.0)
            initial_answer_time_s += float(metadata.get("initial_answer_time_s", 0.0) or 0.0)
            memory_usage = metadata.get("memory_system_api_usage", {})
            if isinstance(memory_usage, dict):
                memory_system_api_calls += _int_metric(memory_usage, "api_calls")
                memory_system_total_tokens += _int_metric(memory_usage, "total_tokens")
            judge_usage = metadata.get("judge_api_usage", {})
            if isinstance(judge_usage, dict):
                judge_api_calls += _int_metric(judge_usage, "api_calls")
                judge_total_tokens += _int_metric(judge_usage, "total_tokens")
            pipeline_usage = metadata.get("pipeline_api_usage", {})
            if isinstance(pipeline_usage, dict):
                pipeline_api_calls += _int_metric(pipeline_usage, "api_calls")
                pipeline_total_tokens += _int_metric(pipeline_usage, "total_tokens")
            diagnostics = metadata.get("diagnostics", {})
            if isinstance(diagnostics, dict):
                saved_records_final = max(
                    saved_records_final, _int_metric(diagnostics, "saved_records")
                )
                storage_chars_final = max(
                    storage_chars_final, _int_metric(diagnostics, "storage_chars")
                )
                interactions_final = max(
                    interactions_final, _int_metric(diagnostics, "interactions")
                )
    return EfficiencySummary(
        count=count,
        ingestion_time_s=ingestion_time_s,
        initial_answer_time_s=initial_answer_time_s,
        memory_system_api_calls=memory_system_api_calls,
        memory_system_total_tokens=memory_system_total_tokens,
        judge_api_calls=judge_api_calls,
        judge_total_tokens=judge_total_tokens,
        pipeline_api_calls=pipeline_api_calls,
        pipeline_total_tokens=pipeline_total_tokens,
        saved_records_final=saved_records_final,
        storage_chars_final=storage_chars_final,
        interactions_final=interactions_final,
    )


def aggregate_directory_summary(results_dir: str | Path) -> dict[str, Any]:
    summary = aggregate_result_files(results_dir).to_dict()
    summary["efficiency"] = aggregate_efficiency_files(results_dir).to_dict()
    return summary
