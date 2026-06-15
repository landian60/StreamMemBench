# Prompt Map

StreamMemBench keeps both English and Chinese prompt files. The current v1
prompts are under `prompts/construction/`, `prompts/evaluation/`, and
`prompts/zh/` with matching filenames.

Natural-language values may remain Chinese because the released benchmark content is Chinese. Field names and JSON contracts follow the public StreamMemBench schema.

## Construction Prompts

| Stage | English | Chinese | Purpose |
| --- | --- | --- | --- |
| Evidence task building | `construction/evidence_task_builder.md` | `zh/construction/evidence_task_builder.md` | Build v1 `evidence_anchors` with `initial_task` and `followup_task` from released stream segments. |
| Evidence revision review | `construction/evidence_revision_reviewer.md` | `zh/construction/evidence_revision_reviewer.md` | Review round-1 anchors and provide revision guidance for the second construction round. |

## Evaluation Prompts

| Stage | English | Chinese | Purpose |
| --- | --- | --- | --- |
| User feedback simulation | `evaluation/user_feedback_simulator.md` | `zh/evaluation/user_feedback_simulator.md` | Simulate user correction after an initial memory-system answer. |
| Memory fidelity audit | `evaluation/memory_fidelity_auditor.md` | `zh/evaluation/memory_fidelity_auditor.md` | Judge whether memory-system evidence preserves required ground-truth statements. |

## Model Defaults

Default construction and judge model settings are documented in
`configs/construction/egolife_v1.yaml` and `configs/evaluation/paper_*.yaml`.

Provider credentials and model overrides should be supplied by environment variables rather than hard-coded into prompts.
