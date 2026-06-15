# Submission and Result Format

StreamMemBench evaluation outputs are JSONL files. Each line is one scored evidence-anchor trajectory.

This document defines the evaluator output contract. It does not imply that a
hosted leaderboard or separate upload service is currently available.

## Required Fields

Each result line must contain:

```json
{
  "run_id": "local",
  "system_name": "rag_raw",
  "participant": "A1_JAKE",
  "day": "DAY1",
  "evidence_id": "jake_workstation_setup",
  "fidelity": 0.0,
  "initial_evidence_use": 0.0,
  "feedback_incorporation": 0.0,
  "followup_reuse": 0.0,
  "initial_answer": "...",
  "feedback": "...",
  "revised_answer": "...",
  "followup_answer": "...",
  "metadata": {}
}
```

Per-item metric values produced by the current evaluator are binary `0` or `1`.
Aggregated means are in `[0, 1]`. Keep the canonical metric names unchanged so
`streammembench aggregate` can read the files.

## Prediction Fields

For external systems, the important generated fields are:

- `initial_answer`: answer to `initial_task.user_request` after stream ingestion.
- `feedback`: feedback supplied by the benchmark feedback simulator or another documented feedback source.
- `revised_answer`: answer to the same initial request after receiving corrective `feedback`; empty when no revision is requested.
- `followup_answer`: answer to `followup_task.user_request` after feedback incorporation.

The public CLI retains `segment_id`, `time_range`, `feedback_type`,
`feedback_incorporation_applicable`, `fidelity_mode`, and `judge_runs` under
public result `metadata`.

The public CLI keeps the main result JSONL concise. Heavy runtime diagnostics,
including memory records, fidelity judgements, feedback majority decisions,
ingestion details, token usage, latency, and system diagnostics, are written to a same-name
`.diagnostics.jsonl` sidecar. The aggregator ignores diagnostic sidecars.

## Label-Leakage Rules

The tested memory system may ingest:

- `stream_segment.text`;
- `stream_segment.observations`;
- `initial_task.user_request`;
- `feedback`;
- `revised_answer` or the current interaction trace;
- `followup_task.user_request`;
- prior system answers and interaction state.

The tested memory system must not ingest:

- `expected_behavior`;
- metric scores;
- judge rationales;
- construction traces or review decisions;
- `evidence_statement` as a direct label;
- `supporting_observations` selected as gold evidence;
- `source_span.raw_indices` as gold pointers.

Those fields are labels or audit metadata for construction and evaluation. They may be used by the evaluator, judge, or analysis scripts, but not by the memory system under test. Memory records copied under result `metadata` are diagnostics from the system under test, not extra input to it.

## Aggregation

Aggregate local results with:

```bash
streammembench aggregate --results results/local
```

The aggregator computes means over JSON and JSONL result files without renaming metric keys.
