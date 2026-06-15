"""Capability metadata for memory-system evaluation adapters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemorySystemCapabilities:
    saved_record_inspection: bool = False
    usage_metrics: bool = False
    exact_resume: bool = False
