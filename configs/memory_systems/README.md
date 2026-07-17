# Memory System Configs

Memory system configs are intentionally thin. RAG baselines are implemented in
this repository. Third-party memory systems should be installed, kept as
ignored local checkouts under `baselines/`, or configured as local services,
then run through `src/streammembench/memory/systems/`.

`streammembench eval` and `streammembench reproduce` automatically load the registered config file for the selected system and merge it with the main benchmark config. Use `--system-config` to override this path for a local experiment.

The paper reproduction configs set `retrieval.top_k: 10`. Adapters use this
same budget for both the initial answer and the feedback-conditioned answer.

Registered systems:

- `rag_raw`
- `rag_extracted`
- `mem0`
- `memos`
- `evermemos`
- `memskill`
- `memoryos`
- `a_mem`

Local checkout environment variables:

- `STREAMMEMBENCH_MEM0_PATH`, default candidate `baselines/mem0`
- `STREAMMEMBENCH_A_MEM_PATH`, default candidate `baselines/a-mem`
- `STREAMMEMBENCH_MEMOS_PATH`, default candidate `baselines/memos/src`
- `STREAMMEMBENCH_MEMORYOS_PATH`, default candidates under `baselines/memoryos`
- `STREAMMEMBENCH_MEMSKILL_PATH`, default candidate `baselines/memskill`

EverMemOS is service-based; set `EVERMEMOS_BASE_URL` or edit
`evermemos.yaml`.
