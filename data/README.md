# Data

This directory contains the public dataset layout, released Chinese and English benchmark versions, and a minimal sample item for local smoke tests.

The full converted release is stored as:

```text
streammembench_v1/          # Chinese
streammembench_v1_en/       # English
  segments/{participant}/{day}.json
  evidence_tasks/{participant}/{day}.clean.json
  metadata.json
source/
  egolife_text/{dense_caption,transcript}.json
```

All public files use evidence/task/feedback field names.

### `streammembench_v1` (Chinese) / `streammembench_v1_en` (English)

Both versions share identical structure and counts:

- 6 participants
- 7 days
- 42 segment files
- 3,347 stream segments in `segments/` (all with video content)
- 2,854 evidence-task items, covering 2,854 unique stream segments with accepted evidence anchors
- 493 stream segments without a public evidence-task item after extraction/review
- 8,107 evidence anchors
- 16,214 tasks

Every segment in `segments/` comes from a time window with at least one
source observation. Time gaps between consecutive segments are implicit
in adjacent `time_range` values.

Field names are English public schema terms. `streammembench_v1` contains Chinese content, and `streammembench_v1_en` contains English content. Both versions use the same release structure and counts.

The files under
`source/egolife_text/` are copied source-text artifacts used only for
repository-local reconstruction of stream windows; raw videos remain upstream
EgoLife resources.

See also:

- `docs/dataset_card.md`
- `docs/data_sources.md`
- `docs/construction_pipeline.md`
- `docs/benchmark_schema.md`
