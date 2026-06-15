# Configs

StreamMemBench separates configuration by responsibility, following the same
basic split used by MemoryBench (`datasets/`, `memory_systems/`) and
MemoryAgentBench (`data_conf/`, `agent_conf/`).

```text
configs/
  construction/       Upstream EgoLife conversion and two-round generation
  datasets/          Released dataset layout and build inspection paths
  evaluation/        Evaluation item selection for public CLI runs
  memory_systems/    Parameters for each system under test
```

## Dataset Configs

`datasets/streammembench_v1.yaml` describes the released StreamMemBench v1
artifacts and is consumed by:

```bash
streammembench build --config configs/datasets/streammembench_v1.yaml
```

This describes the stable outputs produced from the source research pipeline:

```text
processed stream windows -> data/streammembench_v1/segments
reviewed evidence tasks  -> data/streammembench_v1/evidence_tasks
new two-round construction trace -> results/construction/construction_logs
```

The public `build` command inspects and validates released artifacts. It does
not rerun the original LLM construction pipeline.

## Construction Configs

`construction/egolife_v1.yaml` drives the runnable source construction path:

```bash
streammembench prepare --config configs/construction/egolife_v1.yaml --participant A1_JAKE --day DAY1
streammembench construct --config configs/construction/egolife_v1.yaml --participant A1_JAKE --day DAY1 --max-segments 1
```

`prepare` first uses the released public segments under
`data/streammembench_v1/segments`, so it can run from this repository without a
neighboring source checkout. If a requested participant-day is not already
present there, it falls back to the copied EgoLife dense captions and
transcripts under `data/source/egolife_text/` and writes the public
`StreamSegment` schema. `construct` runs the API-backed two-round
builder/reviewer protocol and writes the public `BenchmarkItem` schema; no
legacy AKU/query schema is used.

## Evaluation Configs

- `evaluation/smoke.yaml`: one local sample file; no API keys required with
  `rag_raw`.
- `evaluation/release_sample.yaml`: a small sample from the released task
  files.
- `evaluation/timeline_smoke.yaml`: no-key full-timeline orchestration check.
- `evaluation/paper_sample.yaml`: one-day, one-item formal-protocol check.
- `evaluation/paper_full.yaml`: full chronological paper-style evaluation.

These correspond to data-selection controls from the source evaluation runner,
such as the data path and item/segment/anchor limits.

The paper configs enable full chronological ingestion, LLM user simulation,
LLM fidelity judging, repeated judge voting, saved-record fidelity, ingestion
retries, and per-stage diagnostics.

## Memory-System Configs

Each registered system has one config under `memory_systems/`. The CLI loads
and merges it automatically with the selected evaluation config:

```bash
streammembench eval \
  --system rag_raw \
  --config configs/evaluation/smoke.yaml
```

These configs correspond to the source memory-system bridge and its
memory-model/server settings.
System class registration and availability metadata live in
`src/streammembench/memory/registry.py`, not in YAML.
