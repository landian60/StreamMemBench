# Memory Systems

All registered systems implement `MemorySystem`. In StreamMemBench, a memory
system is evaluated as an agent-like system: it receives first-person stream
records, decides what to preserve, answers user tasks from its memory state, and
can write the evaluated interaction back to memory.

## Complete Agents

Complete agents such as OpenClaw or Hermes can be evaluated through
`streammembench.agents.AgentAdapter`. An agent backend implements four
operations:

- `observe(segment)` receives chronological stream input;
- `act(messages)` produces an assistant response;
- `remember(interaction)` stores the evaluated interaction;
- `reset()` clears state before a new run.

Optional `retrieve`, `inspect_memory_records`, and `diagnostics` methods expose
additional evaluation diagnostics. The adapter converts this agent-facing
contract into the `MemorySystem` interface used by `EvaluationRunner`.

Run the bundled integration example with:

```bash
python -m streammembench.agents.example
```

Use `agents/` for complete agent integrations. Use `memory/systems/` for direct
memory-system integrations and `memory/baselines/` for repository-native
baselines.

The contract is intentionally small enough to wrap either:

- an in-process object;
- a local library client;
- a remote HTTP/gRPC API;
- a retrieval-only baseline;
- a full memory system with its own storage and extraction pipeline.

Primary methods:

- `create(run_id, config)`
- `add_stream_to_memory(segment)`
- `generate_response(user_request)`
- `generate_response_with_feedback(user_request, feedback, history=None)`
- `store_interaction(interaction)`
- `retrieve_memory(query, top_k=10)`
- `reset_memories()`

Optional inspection and lifecycle methods:

- `save_memories()`
- `load_memories()`
- `inspect_memory_records()`
- `diagnostics()`

For compatibility, `ingest_stream_segment`, `retrieve_evidence`, `answer_task`,
`answer_with_feedback`, and `reset` remain aliases around the primary methods.

Registered memory systems:

- `rag_raw`
- `rag_extracted`
- `mem0`
- `memos`
- `evermemos`
- `memskill`
- `memoryos`
- `a_mem`

`rag_raw` and `rag_extracted` are implemented in this repository without
third-party memory-system dependencies. `rag_raw` mirrors the original `ai`
path by storing raw first-person records and assistant interactions directly.
`rag_extracted` mirrors the original `rag` path by using an LLM to extract
compact memories before retrieval. When extraction is unavailable or does not
return valid memories, it saves the source record and marks
`metadata.extraction_status=raw_record_without_llm_extraction`. Reported runs
should disclose when this adapter fallback occurs.

Each registered system has a config file under `configs/memory_systems/`. `streammembench eval` and `streammembench reproduce` load that file automatically and merge it into the main benchmark config. Pass `--system-config` only when you want to test a local variant.

Mem0 can be loaded from an installed `mem0ai` package or from the ignored local
checkout at `baselines/mem0`. The expected upstream revision is recorded in
`baselines/sources.json`. A clean checkout must be installed with
`python -m pip install -e baselines/mem0` before evaluation because Mem0 reads
its installed package metadata during import. Set `STREAMMEMBENCH_MEM0_PATH`
only when using a checkout outside the repository:

```bash
STREAMMEMBENCH_MEM0_PATH=/path/to/mem0 \
streammembench reproduce --system mem0 --config configs/evaluation/release_sample.yaml --output-dir results/reproduction_mem0
```

Mem0 uses its own LLM, embedding, and vector-store configuration, so it is not
part of the no-key smoke path. When no native Mem0 config is provided,
`Mem0System` creates a per-run Qdrant/history store under
`results/memory_state/mem0/<run_id>/` to avoid sharing Mem0's default
`/tmp/qdrant` directory across benchmark runs.

Other third-party systems are connected through their own system files:

- `a_mem`: loads the exact experiment-specific source vendored at
  `baselines/a-mem`, based on upstream `ceffb860` with the compatibility changes
  recorded in `baselines/sources.json`; it writes first-person records with
  `add_note` and retrieves with `search_agentic`.
- `memos`: loads `memos.MOS` from ignored `baselines/memos`, builds a default textual memory cube, writes
  first-person records through the MemOS reader when available, and retrieves
  with `MOS.search`.
- `memoryos`: loads `Memoryos` from ignored `baselines/memoryos`, writes
  first-person records with `add_memory(record, acknowledgement)`, writes
  evaluated interactions in user/assistant order, and retrieves short-, mid-,
  and long-term records.
- `evermemos`: talks to an EverMemOS API service, optionally started from
  ignored `baselines/evermemos`, with `/api/v3/agentic/memorize`
  and `/api/v3/agentic/retrieve_lightweight`. Complete benchmark stream
  segments are sent as forced-complete records without enabling additional
  semantic or event-log extraction, matching the original dataset bridge.
- `memskill`: loads MemSkill's `MemoryBank` from ignored `baselines/memskill`, writes benchmark records into
  the bank with `BAAI/bge-m3` embeddings, and retrieves through the bank's
  retrieval method.

All expected upstream repositories, revisions, and install commands are
recorded in `baselines/sources.json`. These systems do not fall back to private
directories outside the repository.

Before reporting third-party results, install the upstream dependencies or run
the corresponding local environment, fill in `configs/memory_systems/{system}.yaml`
as needed, and keep all system-specific protocol code inside the corresponding
file under `src/streammembench/memory/systems/`.

If a selected target is missing dependencies, credentials, model files, or a
service endpoint, the CLI exits with a clear configuration error instead of
silently substituting one memory system for another.

## Deployment Styles

Use the same `MemorySystem` contract for both deployment styles:

- In-process systems should keep their retrieval/generation loop inside `generate_response` and `generate_response_with_feedback`.
- API-style systems should keep protocol details inside the memory-system implementation and return plain Python values.
- The benchmark runner should never depend on vendor-specific response objects.

## State Boundary

The memory system may store:

- original stream segment observations;
- the user's request;
- the system answer;
- feedback;
- the revised answer or interaction trace.

The memory system must not ingest benchmark-only labels such as expected behavior, evidence statements as labels, gold supporting spans, judge rationales, or metric scores.

## Readability Requirements

Memory-system implementations should keep these operations separate:

- stream-to-memory ingestion;
- memory retrieval or inspection;
- answer generation;
- feedback-based re-answering;
- interaction persistence.

This keeps baselines readable and makes third-party API systems easier to audit.
