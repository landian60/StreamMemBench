# Baseline Source

Use this directory for upstream memory-system source code only when a reported system cannot be installed reliably from a package manager.

Recommended options:

- install stable upstream packages in the evaluation environment;
- vendor small or unstable upstream implementations under `baselines/<system>/`;
- keep local reference checkouts outside the repository when they are not needed for reproduction.

Benchmark adapters live under `src/streammembench/memory/systems/` and
repository-native baselines live under `src/streammembench/memory/baselines/`.
Do not make benchmark runs depend on private paths outside this repository.

The exact A-Mem experiment source is vendored at `baselines/a-mem`. Other local
upstream checkouts may be placed under this directory and ignored by Git. Their
expected repositories and revisions are recorded in `sources.json`.

The vendored A-Mem source is based on upstream revision
`ceffb860f0712bbae97b184d440df62bc910ca8d` and includes three
experiment-specific compatibility commits: `fd12c2e` (response-format
fallback), `7f7b487` (`BAAI/bge-m3` embeddings), and `086e5ea` (memory-evolution
error handling). The vendored tree is the exact source used for the reported
experiments.

Clone the pinned revisions recorded in `sources.json`:

```bash
git clone https://github.com/mem0ai/mem0.git baselines/mem0
git -C baselines/mem0 checkout a623cfaf76ae7379a58be1e837f8a88a9b15a184

git clone https://github.com/MemTensor/MemOS.git baselines/memos
git -C baselines/memos checkout f90187acfaad112e43be13d6f66cdbcfedc127f6

git clone https://github.com/BAI-LAB/MemoryOS.git baselines/memoryos
git -C baselines/memoryos checkout 5acbe2725ae29bfb87b9e982e264f42ff8a12aa8

git clone https://github.com/ViktorAxelsen/MemSkill.git baselines/memskill
git -C baselines/memskill checkout 9907c35f8cc71684d06a1f00e0b9c5c4a7b12c4c

git clone https://github.com/lipps/EverMemOS.git baselines/evermemos
git -C baselines/evermemos checkout 640a628b0017f799dcf3c50c477bf54139478d1e
```

Install the in-process systems as required by their upstream projects. Mem0,
A-Mem, and MemOS support editable installs:

```bash
python -m pip install -e baselines/mem0
python -m pip install -e baselines/a-mem
python -m pip install -e baselines/memos
```

MemoryOS and MemSkill are loaded directly from their configured repository
paths after their dependencies are installed. EverMemOS is evaluated through
its HTTP API and requires the upstream service stack. Except for the vendored
A-Mem source, ignored checkouts are local dependency caches and are not part of
the StreamMemBench release.

StreamMemBench adapters and experiment settings remain tracked under
`src/streammembench/memory/systems/` and `configs/memory_systems/`.
