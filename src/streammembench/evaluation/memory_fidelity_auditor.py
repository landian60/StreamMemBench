"""Memory fidelity auditor abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.utils.llm import OpenAICompatibleLLM, extract_json, prompt_sections
from streammembench.utils.text import token_overlap_score


class MemoryFidelityAuditor(ABC):
    """Score whether memory-system evidence preserves an evidence anchor."""

    @abstractmethod
    def score(
        self,
        memory_system_evidence: str,
        evidence_anchor: EvidenceAnchor,
    ) -> float:
        """Return a score in [0, 1]."""

    def judge(
        self,
        memory_system_evidence: str,
        evidence_anchor: EvidenceAnchor,
    ) -> dict[str, Any]:
        score = self.score(memory_system_evidence, evidence_anchor)
        present = score >= 0.5
        return {
            "source": "lexical_overlap",
            "verdicts": [
                {
                    "index": 0,
                    "evidence_statement": evidence_anchor.evidence_statement,
                    "present": present,
                    "reason": f"lexical_overlap_score={score:.4f}",
                }
            ],
            "summary": {
                "total": 1,
                "present": 1 if present else 0,
                "missing": 0 if present else 1,
                "fidelity_rate": 1.0 if present else 0.0,
            },
            "diagnostic_scores": {"lexical_overlap": score},
        }


class LexicalMemoryFidelityAuditor(MemoryFidelityAuditor):
    """Deterministic lexical auditor for local smoke tests and baselines."""

    def score(
        self,
        memory_system_evidence: str,
        evidence_anchor: EvidenceAnchor,
    ) -> float:
        return token_overlap_score(
            evidence_anchor.evidence_statement,
            memory_system_evidence,
        )


_EMPTY_EVIDENCE = {"zh": "（无）", "en": "(none)"}


class LLMMemoryFidelityAuditor(MemoryFidelityAuditor):
    """Paper-style semantic fidelity judge using the public prompt contract."""

    def __init__(self, config: dict[str, Any], prompt_path: str | Path) -> None:
        self.llm = OpenAICompatibleLLM(config)
        self.system_prompt, self.user_template = prompt_sections(prompt_path)
        self.lang = str(config.get("language", "zh"))

    def judge(
        self,
        memory_system_evidence: str,
        evidence_anchor: EvidenceAnchor,
    ) -> dict[str, Any]:
        raw = self.llm.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": self.user_template.format(
                        ego_name=evidence_anchor.subject,
                        evidence_statements=f"[0] {evidence_anchor.evidence_statement}",
                        memory_system_evidence=memory_system_evidence or _EMPTY_EVIDENCE.get(self.lang, _EMPTY_EVIDENCE["en"]),
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=2048,
        )
        payload = extract_json(raw)
        items = payload.get("items", []) if isinstance(payload, dict) else []
        verdicts = []
        for index, item in enumerate(items[:1]):
            if not isinstance(item, dict):
                continue
            verdicts.append(
                {
                    "index": int(item.get("index", index) or index),
                    "evidence_statement": str(
                        item.get("evidence_statement", evidence_anchor.evidence_statement)
                    ),
                    "present": item.get("present") is True,
                    "reason": str(item.get("reason", "")),
                }
            )
        if not verdicts:
            verdicts = [
                {
                    "index": 0,
                    "evidence_statement": evidence_anchor.evidence_statement,
                    "present": False,
                    "reason": "judge output was empty or unparsable",
                }
            ]
        present_count = sum(1 for item in verdicts if item.get("present"))
        total = len(verdicts)
        return {
            "source": "llm",
            "verdicts": verdicts,
            "summary": {
                "total": total,
                "present": present_count,
                "missing": total - present_count,
                "fidelity_rate": round(present_count / total, 4) if total else 0.0,
            },
        }

    def score(self, memory_system_evidence: str, evidence_anchor: EvidenceAnchor) -> float:
        judgement = self.judge(memory_system_evidence, evidence_anchor)
        return float(judgement.get("summary", {}).get("fidelity_rate", 0.0))

    def diagnostics(self) -> dict[str, int]:
        return self.llm.diagnostics()
