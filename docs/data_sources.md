# Data Sources and Splits

StreamMemBench v1 is derived from the EgoLife project and converted into an
evidence-anchored memory benchmark. The repository releases Chinese and English
versions.

## EgoLife Citation

EgoLife is an egocentric life assistant dataset and project. The local source README identifies:

- Paper: `https://arxiv.org/abs/2503.03803`
- Project page: `https://egolife-ai.github.io/`
- Data collection: `https://huggingface.co/collections/lmms-lab/egolife-67c04574c2a9b64ab312c342`
- Video dataset: `https://huggingface.co/datasets/lmms-lab/EgoLife`
- Code: `https://github.com/EvolvingLMMs-Lab/EgoLife`

If you use StreamMemBench, cite both StreamMemBench and EgoLife when the benchmark data is used.

## Source Subsets

The converted release uses the six one-week EgoLife participants available in the local processed source:

- `A1_JAKE`
- `A2_ALICE`
- `A3_TASHA`
- `A4_LUCIA`
- `A5_KATRINA`
- `A6_SHURE`

For each participant, the release contains `DAY1` through `DAY7`.

## Conversion Provenance

The public release is converted from EgoLife participant-day data through
these artifact classes:

- raw ordered participant-day events;
- processed five-minute stream windows;
- reviewed evidence-task construction outputs.

Public artifacts are stored under `data/streammembench_v1/` and use the public
evidence/task/feedback schema rather than internal construction field names.
The repository also includes copied source text under
`data/source/egolife_text/` for dense captions and transcripts, so public
stream-window reconstruction does not depend on a neighboring source-data
checkout.

`data/streammembench_v1` and `data/streammembench_v1_en` provide the Chinese
and English releases with matching segment and evidence-task structures.

## Split Rule

The committed public stream segmentation follows the prepared five-minute
timeline windows:

- Each participant-day is stored as one segment file.
- Each stream segment is a five-minute window when available.
- Each segment preserves ordered observations as `stream_segment.observations`.
- Evidence-task items are emitted only for segments with accepted evidence anchors.

Each language version contains:

- 42 participant-day segment files
- 3,347 stream segments with source observations
- 2,854 evidence-task items, covering 2,854 unique stream segments with accepted evidence anchors
- 493 stream segments without a public evidence-task item after extraction/review
- 8,107 evidence anchors
- 16,214 tasks

The stream-segment count is the full released memory-system input.
Evidence-task files contain only benchmark items with at least one accepted
evidence anchor. Intermediate empty timeline placeholders are not released.

## Public Layout

```text
data/streammembench_v1/
  segments/{participant}/{day}.json
  evidence_tasks/{participant}/{day}.clean.json
  metadata.json

data/streammembench_v1_en/
  segments/{participant}/{day}.json
  evidence_tasks/{participant}/{day}.clean.json
  metadata.json
```

`segments/` is the memory-system input stream. `evidence_tasks/` is the
benchmark task set.
