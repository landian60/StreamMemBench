# Dataset Card

This document summarizes the public StreamMemBench v1 release for benchmark users.

## Purpose

StreamMemBench evaluates streaming persona memory systems. A system receives time-ordered stream segments, answers an initial user request, receives feedback, and then answers a follow-up request that should reuse the relevant memory.

## Source

StreamMemBench v1 is derived from EgoLife. Cite both StreamMemBench and EgoLife when using the released benchmark data.

The current repository includes Chinese and English five-minute stream windows
and evidence-anchored task pairs. The Chinese release also includes the full
two-round construction traces. Copied EgoLife
dense-caption/transcript text supports repository-local stream reconstruction.
Raw EgoLife videos remain upstream EgoLife resources.

## Language

- Benchmark versions: Chinese and English.
- Schema field names: English.
- `streammembench_v1` contains Chinese stream content, evidence statements,
  user requests, and expected behavior.
- `streammembench_v1_en` contains English stream content, evidence statements,
  user requests, and expected behavior.
- Prompt templates are available in English and Chinese.

Report which language version is used.

## Scope

Current `streammembench_v1` counts:

- 6 participants.
- 7 days per participant.
- 42 segment files.
- 3,347 stream segments with source observations.
- 2,854 benchmark items.
- 8,107 evidence anchors.
- 16,214 tasks.

The English release has the same counts. `segments/` contains the full released
memory stream, and `evidence_tasks/` contains the evaluated task subset with
accepted evidence anchors.

## Intended Use

Use this benchmark to compare how memory systems:

- ingest streaming life-event context;
- retrieve evidence for persona-grounded requests;
- incorporate corrective feedback;
- reuse corrected memory in follow-up interactions.

The deterministic smoke protocol is for wiring and sanity checks.
Paper-quality comparisons should use the documented judge prompt or an
equivalent judge that emits the same metric keys and normalized score range.

## Non-Goals

StreamMemBench v1 is not intended to evaluate:

- general open-domain QA;
- raw video understanding from pixels;
- cross-lingual transfer as a primary metric;
- clinical, legal, financial, or safety-critical assistant quality.

## Sensitive Content and Privacy

The benchmark is derived from egocentric daily-life data. Treat participant identifiers and stream text as research data. Do not attempt to re-identify participants, infer private attributes beyond released annotations, or combine this release with external personal data.

## Known Limitations

- The release covers six participants and one week per participant.
- The release does not commit third-party memory-system source code. Pinned
  upstream checkouts may be kept in ignored `baselines/` directories and are
  connected through the documented memory-system interface.
- The local deterministic judge is a smoke-test approximation, not a replacement for the paper evaluation judge.
- Empty placeholder windows from intermediate processing are excluded from the
  current released segment files.

## Recommended Reporting

When reporting results, include:

- repository commit or release tag;
- dataset version;
- memory-system implementation and version;
- model names and provider settings for generation, feedback, and judging;
- number of evaluated items and evidence anchors;
- all four canonical metrics;
- whether the run used the full release or a sampled config;
- any failed or skipped items.
