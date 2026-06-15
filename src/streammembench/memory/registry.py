"""Registry for benchmark memory systems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from streammembench.memory.base import MemorySystem
from streammembench.memory.capabilities import MemorySystemCapabilities


@dataclass(frozen=True)
class MemorySystemSpec:
    name: str
    system_cls: type[MemorySystem]
    config_file: str
    kind: str
    paper_name: str | None = None
    requires_api: bool = False
    requires_server: bool = False
    notes: str = ""


_REGISTRY: dict[str, MemorySystemSpec] = {}
_BUILTINS_REGISTERED = False


def register_memory_system(
    spec_or_name: MemorySystemSpec | str,
    system_cls: type[MemorySystem] | None = None,
    **metadata: Any,
) -> None:
    if isinstance(spec_or_name, MemorySystemSpec):
        spec = spec_or_name
    else:
        if system_cls is None:
            raise TypeError("system_cls is required when registering by name")
        spec = MemorySystemSpec(
            name=spec_or_name,
            system_cls=system_cls,
            config_file=str(metadata.pop("config_file", "")),
            kind=str(metadata.pop("kind", "memory_system")),
            paper_name=metadata.pop("paper_name", None),
            requires_api=bool(metadata.pop("requires_api", False)),
            requires_server=bool(metadata.pop("requires_server", False)),
            notes=str(metadata.pop("notes", "")),
        )
    if not issubclass(spec.system_cls, MemorySystem):
        raise TypeError(f"System must subclass MemorySystem: {spec.system_cls}")
    _REGISTRY[spec.name] = spec


def _register_builtins() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    from streammembench.memory.baselines.rag_extracted import RagExtractedSystem
    from streammembench.memory.baselines.rag_raw import RagRawSystem
    from streammembench.memory.systems.a_mem import AMemSystem
    from streammembench.memory.systems.evermemos import EverMemosSystem
    from streammembench.memory.systems.mem0 import Mem0System
    from streammembench.memory.systems.memoryos import MemoryOSSystem
    from streammembench.memory.systems.memos import MemOSSystem
    from streammembench.memory.systems.memskill import MemSkillSystem

    register_memory_system(
        MemorySystemSpec(
            name="rag_raw",
            system_cls=RagRawSystem,
            config_file="configs/memory_systems/rag_raw.yaml",
            kind="rag_baseline",
            paper_name="RAG-Raw",
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="rag_extracted",
            system_cls=RagExtractedSystem,
            config_file="configs/memory_systems/rag_extracted.yaml",
            kind="rag_baseline",
            paper_name="RAG-Extracted",
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="mem0",
            system_cls=Mem0System,
            config_file="configs/memory_systems/mem0.yaml",
            kind="memory_system",
            paper_name="Mem0",
            requires_api=True,
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="memos",
            system_cls=MemOSSystem,
            config_file="configs/memory_systems/memos.yaml",
            kind="memory_system",
            paper_name="MemOS",
            requires_api=True,
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="evermemos",
            system_cls=EverMemosSystem,
            config_file="configs/memory_systems/evermemos.yaml",
            kind="memory_system",
            paper_name="EverMemOS",
            requires_api=True,
            requires_server=True,
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="memskill",
            system_cls=MemSkillSystem,
            config_file="configs/memory_systems/memskill.yaml",
            kind="memory_system",
            paper_name="MemSkill",
            requires_api=True,
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="memoryos",
            system_cls=MemoryOSSystem,
            config_file="configs/memory_systems/memoryos.yaml",
            kind="memory_system",
            paper_name="MemoryOS",
            requires_api=True,
        )
    )
    register_memory_system(
        MemorySystemSpec(
            name="a_mem",
            system_cls=AMemSystem,
            config_file="configs/memory_systems/a_mem.yaml",
            kind="memory_system",
            paper_name="A-Mem",
            requires_api=True,
        )
    )
    _BUILTINS_REGISTERED = True


def available_memory_systems() -> list[str]:
    _register_builtins()
    return sorted(_REGISTRY)


def memory_system_specs() -> list[MemorySystemSpec]:
    _register_builtins()
    return [_REGISTRY[name] for name in available_memory_systems()]


def get_memory_system_spec(name: str) -> MemorySystemSpec:
    _register_builtins()
    if name not in _REGISTRY:
        available = ", ".join(available_memory_systems())
        raise KeyError(f"Unknown memory system '{name}'. Available systems: {available}")
    return _REGISTRY[name]


def get_memory_system(name: str) -> type[MemorySystem]:
    return get_memory_system_spec(name).system_cls


def create_memory_system(
    name: str,
    run_id: str,
    config: dict[str, Any] | None = None,
) -> MemorySystem:
    system_cls = get_memory_system(name)
    return system_cls.create(run_id=run_id, config=config)


def get_memory_system_capabilities(
    name: str,
    run_id: str = "capability_probe",
    config: dict[str, Any] | None = None,
) -> MemorySystemCapabilities:
    """Return advertised evaluation capabilities without requiring external setup."""

    del run_id, config
    system_cls = get_memory_system(name)
    return MemorySystemCapabilities(
        saved_record_inspection=bool(
            getattr(system_cls, "supports_saved_record_inspection", False)
        ),
        usage_metrics=bool(getattr(system_cls, "supports_usage_metrics", False)),
        exact_resume=bool(getattr(system_cls, "supports_exact_resume", False)),
    )
