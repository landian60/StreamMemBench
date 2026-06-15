# Reproduction

The repository supports the following commands:

```bash
streammembench build --config configs/datasets/streammembench_v1.yaml
streammembench eval --system rag_raw --config configs/evaluation/smoke.yaml --output results/local/rag_raw.jsonl
streammembench aggregate --results results/local
streammembench reproduce --system rag_raw --config configs/evaluation/release_sample.yaml --output-dir results/reproduction
```

A no-key smoke run is:

```bash
streammembench eval --system rag_raw --config configs/evaluation/smoke.yaml --max-items 1 --output results/local/smoke.jsonl
streammembench aggregate --results results/local
```

An English smoke run uses the English task file and English RAG config:

```bash
streammembench eval --system rag_raw --config configs/evaluation/smoke_en.yaml --system-config configs/memory_systems/rag_raw_en.yaml --max-items 1 --output results/local/smoke_en.jsonl
```

For `eval` and `reproduce`, the command loads the registered memory-system config from `configs/memory_systems/` and merges it with the main benchmark config. To override it:

```bash
streammembench reproduce --system rag_extracted --config configs/evaluation/release_sample.yaml --system-config configs/memory_systems/rag_extracted.yaml --output-dir results/reproduction_rag_extracted
```

`streammembench reproduce` runs a configured evaluation, writes the per-item JSONL results, and writes an aggregate summary. It is intended to reproduce benchmark runs; any presentation artifact can be generated separately from these result files if needed.

The repository does not commit third-party memory-system implementations.
Install released packages or clone pinned upstream sources into ignored
directories under `baselines/`; the adapters are implemented under
`src/streammembench/memory/systems/`. Expected source revisions and install
commands are recorded in `baselines/sources.json`. Missing dependencies,
credentials, model files, or service endpoints fail with an explicit
configuration error.

Related docs:

- `docs/data_sources.md`
- `docs/construction_pipeline.md`
- `docs/memory_systems.md`
- `docs/evaluation.md`
