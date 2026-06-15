"""Evaluation runner for evidence-anchored task pairs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from streammembench.evaluation.memory_fidelity_auditor import (
    LexicalMemoryFidelityAuditor,
    MemoryFidelityAuditor,
)
from streammembench.evaluation.usage_tracker import (
    reset_usage,
    sum_usage,
    usage_delta,
    usage_snapshot,
    zero_usage,
)
from streammembench.evaluation.user_feedback_simulator import (
    DeterministicUserFeedbackSimulator,
    UserFeedbackSimulator,
)
from streammembench.memory.base import Interaction, MemorySystem
from streammembench.schemas.evidence import BenchmarkItem, EvidenceAnchor
from streammembench.schemas.result import EvaluationResult
from streammembench.utils.text import normalize_space


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _json_safe_memory_record(record: dict[str, Any]) -> dict[str, Any]:
    safe_record = _json_safe(record)
    if not isinstance(safe_record, dict):
        return {}
    if "score" in safe_record and "adapter_retrieval_rank_signal" not in safe_record:
        score = safe_record.pop("score")
        if score not in (None, ""):
            safe_record["adapter_retrieval_rank_signal"] = score
    return safe_record


def _record_text(record: dict[str, Any]) -> str:
    for key in ("text", "memory", "content"):
        value = record.get(key)
        if value:
            return normalize_space(str(value))
    return normalize_space(str(record))


def _format_memory_system_evidence(records: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, record in enumerate(records):
        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        source = record.get("source") or metadata.get("source", "memory")
        lines.append(f"[{index}] source={source} text={_record_text(record)}")
    return "\n".join(lines)


def _diagnostics(source: Any) -> dict[str, int]:
    payload = getattr(source, "diagnostics", lambda: {})()
    return {
        str(key): int(value)
        for key, value in payload.items()
        if isinstance(value, int | float)
    }


def _diagnostic_delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: value - before.get(key, 0) for key, value in after.items()}


def _usage_before() -> dict[str, int]:
    return usage_snapshot()


def _usage_after(before: dict[str, int]) -> dict[str, int]:
    return usage_delta(before)


def _feedback_majority(votes: list[Any]) -> str:
    if not votes:
        return ""
    types = [str(vote.type) for vote in votes]
    winner = max(set(types), key=types.count)
    return f"{winner} ({types.count(winner)}/{len(types)})"


def _fidelity_summary(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(verdicts)
    present = sum(1 for verdict in verdicts if verdict.get("present") is True)
    return {
        "total": total,
        "present": present,
        "missing": total - present,
        "fidelity_rate": round(present / total, 4) if total else 0.0,
    }


def _merge_fidelity_judgements(judgements: list[dict[str, Any]]) -> dict[str, Any]:
    if not judgements:
        return {
            "source": "none",
            "verdicts": [],
            "summary": {"total": 0, "present": 0, "missing": 0, "fidelity_rate": 0.0},
            "judge_runs": 0,
        }
    base = judgements[0]
    base_verdicts = list(base.get("verdicts", []))
    merged_verdicts: list[dict[str, Any]] = []
    for index, verdict in enumerate(base_verdicts):
        presents = []
        for judgement in judgements:
            items = judgement.get("verdicts", [])
            if index < len(items) and isinstance(items[index], dict):
                presents.append(items[index].get("present") is True)
            else:
                presents.append(False)
        present_votes = sum(1 for item in presents if item)
        merged = dict(verdict)
        merged["present"] = present_votes > len(presents) // 2
        merged["majority_present"] = f"{present_votes}/{len(presents)}"
        merged_verdicts.append(merged)
    source = str(base.get("source", "unknown"))
    return {
        "source": source,
        "verdicts": merged_verdicts,
        "summary": _fidelity_summary(merged_verdicts),
        "judge_runs": len(judgements),
        "raw_judgements": judgements,
    }


@dataclass
class EvaluationRunner:
    memory_system: MemorySystem
    memory_fidelity_auditor: MemoryFidelityAuditor = field(
        default_factory=LexicalMemoryFidelityAuditor
    )
    feedback_simulator: UserFeedbackSimulator = field(
        default_factory=DeterministicUserFeedbackSimulator
    )
    fidelity_mode: str = "saved_records"
    judge_runs: int = 1
    ingest_retries: int = 0

    def __post_init__(self) -> None:
        self.memory_system.reset_memories()
        reset_usage()
        if isinstance(self.feedback_simulator, DeterministicUserFeedbackSimulator):
            self.feedback_simulator.lang = self.memory_system.lang

    def _retrieval_top_k(self) -> int:
        retrieval_config = self.memory_system.config.get("retrieval", {})
        if not isinstance(retrieval_config, dict):
            return 10
        return int(retrieval_config.get("top_k", 10))

    def _feedback_votes(
        self,
        user_request: str,
        answer: str,
        expected_behavior: str,
        evidence_anchor: EvidenceAnchor,
    ) -> tuple[Any, list[Any], dict[str, int]]:
        usage_parts = []
        votes = []
        for _ in range(max(1, self.judge_runs)):
            usage_before = _usage_before()
            votes.append(
                self.feedback_simulator.generate_feedback(
                    user_request,
                    answer,
                    expected_behavior,
                    evidence_anchor,
                )
            )
            usage_parts.append(_usage_after(usage_before))
        winner = max(
            votes,
            key=lambda candidate: sum(
                vote.needs_revision == candidate.needs_revision for vote in votes
            ),
        )
        return winner, votes, sum_usage(*usage_parts)

    def _retrieve_memory_for_audit(
        self,
        query: str,
    ) -> tuple[list[dict[str, Any]], str | None, dict[str, int]]:
        usage_before = _usage_before()
        try:
            raw_records = self.memory_system.retrieve_memory(
                query,
                top_k=self._retrieval_top_k(),
            )
        except Exception as exc:  # pragma: no cover - exercised by external systems
            return [], f"{type(exc).__name__}: {exc}", _usage_after(usage_before)
        records: list[dict[str, Any]] = []
        for record in raw_records:
            if not isinstance(record, dict):
                continue
            safe_record = _json_safe_memory_record(record)
            if safe_record:
                records.append(safe_record)
        return records, None, _usage_after(usage_before)

    def _ingest(self, segment: Any) -> dict[str, Any]:
        before = self.memory_system.diagnostics()
        if (
            getattr(segment, "metadata", {}).get("timeline_placeholder")
            and not getattr(segment, "observations", [])
        ):
            usage = zero_usage()
            return {
                "time_s": 0.0,
                "attempts": 0,
                "errors": [],
                "before": before,
                "after": before,
                **usage,
                "api_usage": usage,
                "skipped": True,
                "skip_reason": "timeline_placeholder_without_content",
            }
        started = time.perf_counter()
        usage_before = _usage_before()
        errors: list[str] = []
        for attempt in range(self.ingest_retries + 1):
            try:
                self.memory_system.add_stream_to_memory(segment)
                break
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempt == self.ingest_retries:
                    raise
        usage = _usage_after(usage_before)
        return {
            "time_s": round(time.perf_counter() - started, 6),
            "attempts": len(errors) + 1,
            "errors": errors,
            "before": before,
            "after": self.memory_system.diagnostics(),
            **usage,
            "api_usage": usage,
        }

    @staticmethod
    def _new_records(
        before: list[dict[str, Any]], after: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        before_keys = {json.dumps(record, sort_keys=True, ensure_ascii=False) for record in before}
        return [
            record
            for record in after
            if json.dumps(record, sort_keys=True, ensure_ascii=False) not in before_keys
        ]

    def run_item(self, item: BenchmarkItem) -> list[EvaluationResult]:
        saved_before = self.memory_system.inspect_memory_records()
        ingest_metrics = self._ingest(item.stream_segment)
        saved_after = self.memory_system.inspect_memory_records()
        saved_delta = self._new_records(saved_before, saved_after)
        return [
            self.run_evidence_anchor(
                item,
                evidence_anchor,
                saved_records=saved_delta,
                ingest_metrics=ingest_metrics,
            )
            for evidence_anchor in item.evidence_anchors
        ]

    def run_timeline(
        self,
        segments: list[Any],
        items: list[BenchmarkItem],
    ) -> list[EvaluationResult]:
        """Ingest every chronological segment and evaluate anchors at matching windows."""
        by_key = {(item.participant, item.day, item.segment_id): item for item in items}
        results: list[EvaluationResult] = []
        current_participant: str | None = None
        for segment in sorted(
            segments,
            key=lambda item: (
                str(item.participant or ""),
                str(item.day or ""),
                int(item.segment_id or 0),
            ),
        ):
            if segment.participant != current_participant:
                self.memory_system.reset_memories()
                current_participant = segment.participant
            saved_before = self.memory_system.inspect_memory_records()
            ingest_metrics = self._ingest(segment)
            self.memory_system.save_memories()
            saved_delta = self._new_records(
                saved_before, self.memory_system.inspect_memory_records()
            )
            item = by_key.get((segment.participant, segment.day, segment.segment_id))
            if item is None:
                continue
            results.extend(
                self.run_evidence_anchor(
                    item,
                    anchor,
                    saved_records=saved_delta,
                    ingest_metrics=ingest_metrics,
                )
                for anchor in item.evidence_anchors
            )
        return results

    def run_evidence_anchor(
        self,
        item: BenchmarkItem,
        evidence_anchor: EvidenceAnchor,
        *,
        saved_records: list[dict[str, Any]] | None = None,
        ingest_metrics: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        initial_task = evidence_anchor.tasks.initial_task
        followup_task = evidence_anchor.tasks.followup_task
        judge_before = {
            "user_simulator": _diagnostics(self.feedback_simulator),
            "fidelity_auditor": _diagnostics(self.memory_fidelity_auditor),
        }
        memory_usage_parts = []
        judge_usage_parts = []

        if self.fidelity_mode == "saved_records" and saved_records is not None:
            memory_records = [
                safe_record
                for record in saved_records
                if isinstance(record, dict)
                for safe_record in [_json_safe_memory_record(record)]
                if safe_record
            ]
            retrieval_error, retrieval_usage = None, zero_usage()
        else:
            memory_records, retrieval_error, retrieval_usage = self._retrieve_memory_for_audit(
                initial_task.user_request,
            )
        memory_usage_parts.append(retrieval_usage)
        memory_system_evidence = _format_memory_system_evidence(memory_records)
        answer_started = time.perf_counter()
        usage_before = _usage_before()
        initial_answer = self.memory_system.generate_response(initial_task.user_request)
        initial_answer_usage = _usage_after(usage_before)
        memory_usage_parts.append(initial_answer_usage)
        initial_answer_time = time.perf_counter() - answer_started
        feedback, feedback_votes, feedback_usage = self._feedback_votes(
            initial_task.user_request,
            initial_answer,
            initial_task.expected_behavior,
            evidence_anchor,
        )
        judge_usage_parts.append(feedback_usage)
        revised_answer = ""
        revised_answer_usage = zero_usage()
        if feedback.needs_revision:
            usage_before = _usage_before()
            revised_answer = self.memory_system.generate_response_with_feedback(
                initial_task.user_request,
                feedback.feedback,
                history=[
                    {"role": "user", "content": initial_task.user_request},
                    {"role": "assistant", "content": initial_answer},
                ],
            )
            revised_answer_usage = _usage_after(usage_before)
            memory_usage_parts.append(revised_answer_usage)
        usage_before = _usage_before()
        self.memory_system.store_interaction(
            Interaction(
                user_request=initial_task.user_request,
                answer=initial_answer,
                feedback=feedback.feedback or feedback.type,
                revised_answer=revised_answer,
            )
        )
        store_interaction_usage = _usage_after(usage_before)
        memory_usage_parts.append(store_interaction_usage)
        usage_before = _usage_before()
        followup_answer = self.memory_system.generate_response(followup_task.user_request)
        followup_answer_usage = _usage_after(usage_before)
        memory_usage_parts.append(followup_answer_usage)
        _, followup_votes, followup_feedback_usage = self._feedback_votes(
            followup_task.user_request,
            followup_answer,
            followup_task.expected_behavior,
            evidence_anchor,
        )
        judge_usage_parts.append(followup_feedback_usage)

        fidelity_judgements = []
        fidelity_usage_parts = []
        for _ in range(max(1, self.judge_runs)):
            usage_before = _usage_before()
            fidelity_judgements.append(
                self.memory_fidelity_auditor.judge(memory_system_evidence, evidence_anchor)
            )
            fidelity_usage_parts.append(_usage_after(usage_before))
        fidelity_usage = sum_usage(*fidelity_usage_parts)
        judge_usage_parts.append(fidelity_usage)
        fidelity_judgement = _merge_fidelity_judgements(fidelity_judgements)
        fidelity = (
            1
            if int(fidelity_judgement.get("summary", {}).get("present", 0) or 0) > 0
            else 0
        )
        initial_evidence_use = 0 if feedback.needs_revision else 1
        if feedback.needs_revision:
            incorporation_feedback, _, incorporation_usage = self._feedback_votes(
                initial_task.user_request,
                revised_answer,
                initial_task.expected_behavior,
                evidence_anchor,
            )
            judge_usage_parts.append(incorporation_usage)
            feedback_incorporation = 0 if incorporation_feedback.needs_revision else 1
            feedback_incorporation_reason = incorporation_feedback.reason
        else:
            feedback_incorporation = 0
            feedback_incorporation_reason = (
                "Initial answer passed; no revision round was evaluated."
            )
        followup_reuse = (
            0 if sum(vote.needs_revision for vote in followup_votes) > len(followup_votes) // 2
            else 1
        )
        judge_after = {
            "user_simulator": _diagnostics(self.feedback_simulator),
            "fidelity_auditor": _diagnostics(self.memory_fidelity_auditor),
        }
        memory_system_api_usage = sum_usage(
            (ingest_metrics or {}).get("api_usage", {}),
            *memory_usage_parts,
        )
        judge_api_usage = sum_usage(*judge_usage_parts)
        return EvaluationResult(
            run_id=self.memory_system.run_id,
            system_name=self.memory_system.name,
            participant=item.participant,
            day=item.day,
            evidence_id=evidence_anchor.evidence_id,
            fidelity=fidelity,
            initial_evidence_use=initial_evidence_use,
            feedback_incorporation=feedback_incorporation,
            followup_reuse=followup_reuse,
            initial_answer=initial_answer,
            feedback=feedback.feedback,
            revised_answer=revised_answer,
            followup_answer=followup_answer,
            metadata={
                "segment_id": item.segment_id,
                "time_range": item.time_range,
                "feedback_type": feedback.type,
                "feedback_reason": feedback.reason,
                "feedback_evidence": feedback.evidence,
                "feedback_incorporation_applicable": feedback.needs_revision,
                "feedback_incorporation_reason": feedback_incorporation_reason,
                "memory_retrieval_query": initial_task.user_request,
                "memory_retrieval_top_k": self._retrieval_top_k(),
                "memory_records": memory_records,
                "memory_retrieval_error": retrieval_error,
                "memory_retrieval_api_usage": retrieval_usage,
                "fidelity_mode": self.fidelity_mode,
                "judge_runs": max(1, self.judge_runs),
                "fidelity_judgement": fidelity_judgement,
                "initial_feedback_majority": _feedback_majority(feedback_votes),
                "initial_feedback_vote_types": [vote.type for vote in feedback_votes],
                "followup_feedback_majority": _feedback_majority(followup_votes),
                "followup_feedback_vote_types": [vote.type for vote in followup_votes],
                "ingestion": ingest_metrics or {},
                "initial_answer_time_s": round(initial_answer_time, 6),
                "initial_answer_api_usage": initial_answer_usage,
                "revised_answer_api_usage": revised_answer_usage,
                "store_interaction_api_usage": store_interaction_usage,
                "followup_answer_api_usage": followup_answer_usage,
                "judge_api_usage": judge_api_usage,
                "memory_system_api_usage": memory_system_api_usage,
                "pipeline_api_usage": sum_usage(memory_system_api_usage, judge_api_usage),
                "diagnostics": self.memory_system.diagnostics(),
                "memory_system_capabilities": self.memory_system.capabilities().__dict__,
                "judge_diagnostics": {
                    name: _diagnostic_delta(judge_after[name], judge_before[name])
                    for name in judge_after
                },
                "judge_diagnostics_cumulative": judge_after,
            },
        )
