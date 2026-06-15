"""Command line interface for StreamMemBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from streammembench.config import (
    ConfigError,
    StreamMemBenchConfig,
    load_config,
    merge_config_data,
)
from streammembench.construction.exporters import (
    export_benchmark_day,
    export_construction_logs,
)
from streammembench.construction.llm_stages import (
    LLMEvidenceRevisionReviewer,
    LLMEvidenceTaskBuilder,
)
from streammembench.construction.pipeline import BuildPipeline
from streammembench.construction.source_egolife import (
    build_egolife_segments,
    export_segment_day,
    load_prepared_segment_day,
)
from streammembench.construction.two_round import TwoRoundConstructionPipeline
from streammembench.evaluation.aggregation import aggregate_directory_summary
from streammembench.evaluation.memory_fidelity_auditor import LLMMemoryFidelityAuditor
from streammembench.evaluation.runner import EvaluationRunner
from streammembench.evaluation.usage_tracker import install_usage_tracking
from streammembench.evaluation.user_feedback_simulator import LLMUserFeedbackSimulator
from streammembench.memory.base import MemorySystemUnavailableError
from streammembench.memory.registry import (
    available_memory_systems,
    create_memory_system,
    get_memory_system_capabilities,
    get_memory_system_spec,
    memory_system_specs,
)
from streammembench.schemas.evidence import BenchmarkItem
from streammembench.utils.io import read_json, write_json, write_jsonl
from streammembench.utils.llm import LLMUnavailableError

PUBLIC_RESULT_METADATA_KEYS = {
    "segment_id",
    "time_range",
    "feedback_type",
    "feedback_incorporation_applicable",
    "fidelity_mode",
    "judge_runs",
}


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _diagnostics_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.diagnostics{output_path.suffix}")


def _write_evaluation_results(payload: list[dict[str, Any]], output_path: Path) -> Path:
    public_results = []
    diagnostics = []
    for result in payload:
        metadata = dict(result.get("metadata", {}))
        public_result = dict(result)
        public_result["metadata"] = {
            key: metadata[key] for key in PUBLIC_RESULT_METADATA_KEYS if key in metadata
        }
        public_results.append(public_result)
        diagnostics.append(
            {
                "run_id": result.get("run_id", ""),
                "system_name": result.get("system_name", ""),
                "participant": result.get("participant", ""),
                "day": result.get("day", ""),
                "evidence_id": result.get("evidence_id", ""),
                "metadata": metadata,
            }
        )
    write_jsonl(public_results, output_path)
    diagnostics_path = _diagnostics_path(output_path)
    write_jsonl(diagnostics, diagnostics_path)
    return diagnostics_path


def _resolve_config_path(config: StreamMemBenchConfig, path: str | Path) -> Path:
    raw_path = Path(path)
    if raw_path.is_absolute():
        return raw_path
    return (config.project_root or Path.cwd()) / raw_path


def _load_run_config(
    config_path: str | Path,
    system: str,
    system_config_path: str | Path | None = None,
) -> tuple[StreamMemBenchConfig, Path | None]:
    base_config = load_config(config_path)
    selected_system_config = system_config_path
    if selected_system_config is None:
        selected_system_config = get_memory_system_spec(system).config_file
    if not selected_system_config:
        return base_config, None

    resolved_system_config = _resolve_config_path(base_config, selected_system_config)
    if not resolved_system_config.exists():
        raise ConfigError(f"Memory-system config does not exist: {resolved_system_config}")

    system_config = load_config(resolved_system_config)
    merged_config = StreamMemBenchConfig(
        data=merge_config_data(base_config.data, system_config.data),
        path=base_config.path,
        project_root=base_config.project_root,
    )
    return merged_config, resolved_system_config


def _cmd_build(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    pipeline = BuildPipeline.from_config(config)
    segment_paths = pipeline.segment_paths()
    segments = pipeline.load_segments()
    evidence_paths = pipeline.evidence_task_paths()
    stream_segment_keys = {
        (segment.participant, segment.day, segment.segment_id)
        for segment in segments
        if segment.participant is not None and segment.day is not None
    }
    evidence_task_items = 0
    evidence_anchors = 0
    evidence_segment_keys: set[tuple[str, str, int]] = set()
    for path in evidence_paths:
        evidence_payload = read_json(path)
        for item in evidence_payload.get("items", []):
            evidence_task_items += 1
            evidence_anchors += len(item.get("evidence_anchors", []))
            evidence_segment_keys.add(
                (
                    str(item.get("participant", evidence_payload.get("participant", ""))),
                    str(item.get("day", evidence_payload.get("day", ""))),
                    int(item.get("segment_id", -1)),
                )
            )
    payload = {
        "command": "build",
        "dataset": config.get("dataset.name", "streammembench"),
        "segment_files": len(segment_paths),
        "segments": len(segments),
        "stream_segments_total": len(segments),
        "segments_with_evidence_task_items": len(evidence_segment_keys),
        "segments_without_evidence_task_items": len(stream_segment_keys - evidence_segment_keys),
        "empty_text_stream_segments": sum(1 for segment in segments if not segment.text.strip()),
        "empty_observation_stream_segments": sum(
            1 for segment in segments if not segment.observations
        ),
        "evidence_task_files": len(evidence_paths),
        "evidence_task_items": evidence_task_items,
        "evidence_anchors": evidence_anchors,
        "output_dir": str(pipeline.output_dir) if pipeline.output_dir else None,
    }
    _print_json(payload)
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    prepared_root = config.get("source.prepared_segment_dir")
    prepared_path = None
    if prepared_root:
        prepared_path = _resolve_config_path(
            config, Path(str(prepared_root)) / args.participant / f"{args.day}.json"
        )
    if prepared_path is not None and prepared_path.exists():
        segments = load_prepared_segment_day(
            prepared_path, participant=args.participant, day=args.day
        )
        source_mode = "prepared_public_segments"
    else:
        segments = build_egolife_segments(
            dense_caption_path=config.resolve_path("source.dense_caption_path"),
            transcript_path=config.resolve_path("source.transcript_path"),
            participant=args.participant,
            day=args.day,
            language=str(config.get("source.language", "cn")),
        )
        source_mode = "egolife_text_dense_transcript"
    output_path = (
        Path(args.output)
        if args.output
        else config.resolve_path("construction.segment_output_dir")
        / args.participant
        / f"{args.day}.json"
    )
    export_segment_day(segments, output_path)
    _print_json(
        {
            "command": "prepare",
            "participant": args.participant,
            "day": args.day,
            "segments": len(segments),
            "placeholder_segments": sum(
                1 for segment in segments if segment.metadata.get("timeline_placeholder")
            ),
            "output": str(output_path),
            "source_mode": source_mode,
        }
    )
    return 0


def _cmd_construct(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    segment_path = (
        Path(args.segments)
        if args.segments
        else config.resolve_path("construction.segment_output_dir")
        / args.participant
        / f"{args.day}.json"
    )
    from streammembench.construction.preprocess import load_stream_segments

    segments = load_stream_segments(segment_path)
    if args.max_segments is not None:
        segments = segments[: args.max_segments]
    builder = LLMEvidenceTaskBuilder(
        config.data, config.resolve_path("construction.builder_prompt")
    )
    reviewer = LLMEvidenceRevisionReviewer(
        config.data, config.resolve_path("construction.reviewer_prompt")
    )
    items, logs = TwoRoundConstructionPipeline(builder, reviewer).run(segments)
    evidence_path = config.resolve_path("construction.evidence_output_dir") / args.participant / (
        f"{args.day}.clean.json"
    )
    log_path = config.resolve_path("construction.log_output_dir") / args.participant / (
        f"{args.day}.json"
    )
    export_benchmark_day(items, evidence_path)
    export_construction_logs(
        logs,
        log_path,
        participant=args.participant,
        day=args.day,
    )
    _print_json(
        {
            "command": "construct",
            "participant": args.participant,
            "day": args.day,
            "segments": len(segments),
            "items": len(items),
            "evidence_anchors": sum(len(item.evidence_anchors) for item in items),
            "evidence_output": str(evidence_path),
            "log_output": str(log_path),
        }
    )
    return 0


def _items_from_payload(raw_payload: Any, raw_path: Path) -> list[BenchmarkItem]:
    raw_items = raw_payload.get("items", raw_payload if isinstance(raw_payload, list) else [])
    if not isinstance(raw_items, list):
        raise ConfigError(f"Evaluation items must be a list or an object with items: {raw_path}")
    return [BenchmarkItem.from_dict(item) for item in raw_items]


def _load_items(
    config: StreamMemBenchConfig,
    max_items: int | None = None,
) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    if config.get("evaluation.items_glob") is not None:
        root = config.project_root or Path.cwd()
        for raw_path in sorted(root.glob(str(config.get("evaluation.items_glob")))):
            items.extend(_items_from_payload(read_json(raw_path), raw_path))
    else:
        raw_path = config.resolve_path("evaluation.items_path", "data/samples/mini_stream.json")
        items.extend(_items_from_payload(read_json(raw_path), raw_path))

    configured_max_items = config.get("evaluation.max_items")
    limit = max_items if max_items is not None else configured_max_items
    if limit is not None:
        items = items[: int(limit)]
    return items


def _load_items_from_config(
    config_path: str | Path,
    max_items: int | None = None,
) -> list[BenchmarkItem]:
    return _load_items(load_config(config_path), max_items=max_items)


def _load_timeline_segments(config: StreamMemBenchConfig) -> list[Any]:
    from streammembench.construction.preprocess import load_stream_segments

    timeline_glob = config.get("evaluation.timeline_glob")
    if timeline_glob is None:
        return []
    root = config.project_root or Path.cwd()
    segments = []
    for path in sorted(root.glob(str(timeline_glob))):
        segments.extend(load_stream_segments(path))
    return segments


def _make_runner(config: StreamMemBenchConfig, system: Any) -> EvaluationRunner:
    runner = EvaluationRunner(
        memory_system=system,
        fidelity_mode=str(config.get("evaluation.fidelity_mode", "saved_records")),
        judge_runs=int(config.get("evaluation.judge_runs", 1)),
        ingest_retries=int(config.get("evaluation.ingest_retries", 0)),
    )
    if str(config.get("evaluation.judge", "deterministic")) == "llm":
        runner.feedback_simulator = LLMUserFeedbackSimulator(
            config.data, config.resolve_path("evaluation.user_simulator_prompt")
        )
        runner.memory_fidelity_auditor = LLMMemoryFidelityAuditor(
            config.data, config.resolve_path("evaluation.fidelity_prompt")
        )
    return runner


def _run_configured_evaluation(
    config: StreamMemBenchConfig,
    system: Any,
    *,
    max_items: int | None,
) -> list[Any]:
    runner = _make_runner(config, system)
    items = _load_items(config, max_items=max_items)
    timeline = _load_timeline_segments(config)
    if timeline:
        return runner.run_timeline(timeline, items)
    results = []
    for item in items:
        results.extend(runner.run_item(item))
    return results


def _cmd_eval(args: argparse.Namespace) -> int:
    config, system_config = _load_run_config(args.config, args.system, args.system_config)
    install_usage_tracking()
    system = create_memory_system(args.system, run_id=args.run_id, config=config.data)
    results = _run_configured_evaluation(config, system, max_items=args.max_items)

    payload = [result.to_dict() for result in results]
    diagnostics_path = None
    if args.output:
        output_path = Path(args.output)
        diagnostics_path = _write_evaluation_results(payload, output_path)
    _print_json(
        {
            "command": "eval",
            "system": args.system,
            "items": len(results),
            "output": str(args.output) if args.output else None,
            "diagnostics_output": str(diagnostics_path) if diagnostics_path else None,
            "system_config": str(system_config) if system_config else None,
        }
    )
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    summary = aggregate_directory_summary(Path(args.results))
    _print_json({"command": "aggregate", "summary": summary})
    return 0


def _cmd_systems(args: argparse.Namespace) -> int:
    del args
    _print_json(
        {
            "command": "systems",
            "systems": [
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "paper_name": spec.paper_name,
                    "requires_api": spec.requires_api,
                    "requires_server": spec.requires_server,
                    "config_file": spec.config_file,
                    "capabilities": get_memory_system_capabilities(spec.name).__dict__,
                }
                for spec in memory_system_specs()
            ],
        }
    )
    return 0


def _cmd_reproduce(args: argparse.Namespace) -> int:
    config, system_config = _load_run_config(args.config, args.system, args.system_config)
    output_dir = Path(args.output_dir)
    output_path = output_dir / f"{args.system}.jsonl"
    summary_path = output_dir / "summary.json"

    install_usage_tracking()
    system = create_memory_system(args.system, run_id=args.run_id, config=config.data)
    results = _run_configured_evaluation(config, system, max_items=args.max_items)

    payload = [result.to_dict() for result in results]
    diagnostics_path = _write_evaluation_results(payload, output_path)
    summary = aggregate_directory_summary(output_dir)
    write_json(summary, summary_path)
    _print_json(
        {
            "command": "reproduce",
            "config": str(args.config),
            "items": len(results),
            "output": str(output_path),
            "diagnostics_output": str(diagnostics_path),
            "run_id": args.run_id,
            "status": "completed",
            "summary": summary,
            "summary_path": str(summary_path),
            "system": args.system,
            "system_config": str(system_config) if system_config else None,
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="streammembench")
    parser.add_argument("--version", action="store_true", help="Print package version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    build = subparsers.add_parser("build", help="Build or inspect benchmark evidence tasks.")
    build.add_argument("--config", required=True, help="Dataset construction config.")
    build.set_defaults(func=_cmd_build)

    prepare = subparsers.add_parser(
        "prepare", help="Convert upstream EgoLife annotations into public stream segments."
    )
    prepare.add_argument("--config", required=True, help="Construction config.")
    prepare.add_argument("--participant", required=True)
    prepare.add_argument("--day", required=True)
    prepare.add_argument("--output", help="Optional segment-day output path.")
    prepare.set_defaults(func=_cmd_prepare)

    construct = subparsers.add_parser(
        "construct", help="Run two-round evidence/task construction on public segments."
    )
    construct.add_argument("--config", required=True, help="Construction config.")
    construct.add_argument("--participant", required=True)
    construct.add_argument("--day", required=True)
    construct.add_argument("--segments", help="Optional prepared segment-day path.")
    construct.add_argument("--max-segments", type=int)
    construct.set_defaults(func=_cmd_construct)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a memory system.")
    eval_parser.add_argument("--system", required=True, choices=available_memory_systems())
    eval_parser.add_argument("--config", required=True, help="Evaluation config.")
    eval_parser.add_argument("--run-id", default="local", help="Run identifier.")
    eval_parser.add_argument(
        "--system-config",
        help="Optional memory-system config. Defaults to the registered config file.",
    )
    eval_parser.add_argument("--output", help="Optional JSONL result path.")
    eval_parser.add_argument(
        "--max-items",
        type=int,
        help="Optional maximum number of benchmark items to evaluate.",
    )
    eval_parser.set_defaults(func=_cmd_eval)

    aggregate = subparsers.add_parser("aggregate", help="Aggregate JSON or JSONL result files.")
    aggregate.add_argument("--results", required=True, help="Directory containing result files.")
    aggregate.set_defaults(func=_cmd_aggregate)

    systems = subparsers.add_parser("systems", help="List registered memory systems.")
    systems.set_defaults(func=_cmd_systems)

    reproduce = subparsers.add_parser("reproduce", help="Run a reproducible evaluation.")
    reproduce.add_argument("--system", default="rag_raw", choices=available_memory_systems())
    reproduce.add_argument("--config", default="configs/evaluation/release_sample.yaml")
    reproduce.add_argument(
        "--system-config",
        help="Optional memory-system config. Defaults to the registered config file.",
    )
    reproduce.add_argument("--run-id", default="reproduce")
    reproduce.add_argument("--output-dir", default="results/reproduction")
    reproduce.add_argument(
        "--max-items",
        type=int,
        help="Optional maximum number of benchmark items to evaluate.",
    )
    reproduce.set_defaults(func=_cmd_reproduce)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from streammembench import __version__

        print(__version__)
        return 0
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except (ConfigError, LLMUnavailableError, MemorySystemUnavailableError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
