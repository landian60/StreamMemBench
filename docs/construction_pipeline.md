# Construction Pipeline

StreamMemBench is released in Chinese and English versions. Both versions use
English public field names and have the same public schema and item counts.

## Language Policy

- Schema fields are English: `evidence_statement`, `supporting_observations`, `initial_task`, `followup_task`, `feedback`.
- `data/streammembench_v1` contains Chinese content.
- `data/streammembench_v1_en` contains English content.
- Prompt templates are kept in both English and Chinese and match the public
  JSON schema.

## Prompt Correspondence

| Stage | Public prompt | Source role | Output artifact |
| --- | --- | --- | --- |
| Evidence-task construction | `prompts/construction/evidence_task_builder.md` | Build v1 `evidence_anchors` and `tasks.initial_task/followup_task` from released stream segments | `evidence_tasks/{participant}/{day}.clean.json` |
| Evidence revision review | `prompts/construction/evidence_revision_reviewer.md` | Review round-1 anchors and provide revision guidance for the second construction round | `construction_logs/{participant}/{day}.json` |
| User feedback simulation | `prompts/evaluation/user_feedback_simulator.md` | User correction simulation | evaluation result `feedback` |
| Fidelity and metric judging | `prompts/evaluation/memory_fidelity_auditor.md` | Memory fidelity audit | evaluation metric fields |

The public construction runner uses provider-neutral OpenAI-compatible settings
and writes the current public schema directly:

```text
released public segments or EgoLife dense caption + transcript
  -> five-minute StreamSegment windows
  -> round-one EvidenceAnchor generation
  -> reviewer feedback
  -> round-two EvidenceAnchor revision
  -> BenchmarkItem files and construction logs
```

```bash
streammembench prepare --config configs/construction/egolife_v1.yaml --participant A1_JAKE --day DAY1
streammembench construct --config configs/construction/egolife_v1.yaml --participant A1_JAKE --day DAY1
```

The older internal AKU/query schema is not part of this path.

`configs/construction/egolife_v1.yaml` prefers the committed public timeline in
`data/streammembench_v1/segments`, which reproduces the release exactly without
depending on folders outside this repository. The copied
`data/source/egolife_text/dense_caption.json` and `transcript.json` files are
kept as a repository-local fallback for regenerating five-minute stream windows
from source text. EgoLife scene-caption files are not required by the current
public construction path.

The released segment files contain only windows with source observations.
Empty placeholder windows from intermediate processing are not part of the
current Chinese or English release.

## Source Correspondence

The released construction artifacts correspond to the source research stages:

```text
processed stream windows
  -> two-round evidence/task construction
  -> evidence/task review and revision
  -> accepted evidence-task files and construction logs
```

See `configs/README.md` for the boundary between released dataset configs,
public evaluation configs, and memory-system configs.

## Multi-Stage Artifacts

Recommended artifact layout:

```text
data/streammembench_v1/
  segments/             public stream input after time-window splitting
  evidence_tasks/       accepted evidence anchors and task pairs

data/streammembench_v1_en/
  segments/             English public stream input
  evidence_tasks/       English evidence anchors and task pairs

results/
  construction/         newly generated construction outputs
  evaluation/           per-system JSONL evaluation outputs
  reproduction/         reproduce-command outputs and summaries
```

Construction generates its logs under `results/construction/construction_logs/`.

## Stability Checks

A valid constructed item must satisfy:

- one stream segment has ordered observations;
- each evidence anchor has at least one task pair;
- each task has `user_request` and `expected_behavior`;
- `source_span.raw_indices` points back to stream evidence when available;
- no internal construction field names are required by public consumers.
