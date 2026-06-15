"""User feedback simulator abstractions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from streammembench.evaluation.metrics import evidence_use_score, expected_behavior_score
from streammembench.schemas.evidence import EvidenceAnchor
from streammembench.utils.llm import OpenAICompatibleLLM, extract_json, prompt_sections


@dataclass(frozen=True)
class UserFeedback:
    type: str
    feedback: str
    reason: str = ""
    evidence: list[dict[str, Any]] = field(default_factory=list)

    @property
    def needs_revision(self) -> bool:
        return self.type in {"需要修改", "revise"}


class UserFeedbackSimulator(ABC):
    """Generate feedback after an initial answer."""

    @abstractmethod
    def generate_feedback(
        self,
        user_request: str,
        answer: str,
        expected_behavior: str,
        evidence_anchor: EvidenceAnchor,
    ) -> UserFeedback:
        """Return feedback that can be supplied to the memory system."""


_DET_FEEDBACK = {
    "zh": {
        "affirm_type": "肯定",
        "affirm_reason": "首答已覆盖关键证据并满足任务要求。",
        "affirm_feedback": "这个回答可以。",
        "revise_type": "需要修改",
        "revise_reason": "首答缺少关键证据或没有满足任务要求。",
        "revise_feedback": "这里需要补充一个关键信息：{evidence} 请基于这一点重新回答我的问题。",
    },
    "en": {
        "affirm_type": "affirm",
        "affirm_reason": "The first answer covers key evidence and meets the task requirements.",
        "affirm_feedback": "This answer is fine.",
        "revise_type": "revise",
        "revise_reason": "The first answer misses key evidence or does not meet the task requirements.",
        "revise_feedback": (
            "A key piece of information needs to be added: {evidence} "
            "Please re-answer my question based on this."
        ),
    },
}


class DeterministicUserFeedbackSimulator(UserFeedbackSimulator):
    """Local feedback simulator for no-key smoke tests."""

    def __init__(self, lang: str = "zh") -> None:
        self.lang = lang

    def generate_feedback(
        self,
        user_request: str,
        answer: str,
        expected_behavior: str,
        evidence_anchor: EvidenceAnchor,
    ) -> UserFeedback:
        del user_request
        s = _DET_FEEDBACK.get(self.lang, _DET_FEEDBACK["en"])
        evidence = [
            {
                "evidence_statement": evidence_anchor.evidence_statement,
                "quote_hints": [
                    item.metadata.get("quote_hint", item.text)
                    for item in evidence_anchor.supporting_observations
                ],
            }
        ]
        if (
            evidence_use_score(answer, evidence_anchor) >= 0.5
            and expected_behavior_score(answer, expected_behavior) >= 0.3
        ):
            return UserFeedback(
                type=s["affirm_type"],
                reason=s["affirm_reason"],
                feedback=s["affirm_feedback"],
                evidence=evidence,
            )
        return UserFeedback(
            type=s["revise_type"],
            reason=s["revise_reason"],
            feedback=s["revise_feedback"].format(
                evidence=evidence_anchor.evidence_statement
            ),
            evidence=evidence,
        )


class LLMUserFeedbackSimulator(UserFeedbackSimulator):
    """Paper-style LLM user simulator using the public prompt contract."""

    def __init__(self, config: dict[str, Any], prompt_path: str | Path) -> None:
        self.llm = OpenAICompatibleLLM(config)
        self.system_prompt, self.user_template = prompt_sections(prompt_path)

    def generate_feedback(
        self,
        user_request: str,
        answer: str,
        expected_behavior: str,
        evidence_anchor: EvidenceAnchor,
    ) -> UserFeedback:
        supporting = [item.to_dict() for item in evidence_anchor.supporting_observations]
        raw = self.llm.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": self.user_template.format(
                        user=evidence_anchor.subject,
                        user_task=user_request,
                        agent_response=answer,
                        expected_behavior=expected_behavior,
                        evidence_statement=evidence_anchor.evidence_statement,
                        supporting_observations=json.dumps(supporting, ensure_ascii=False),
                        raw_evidence=json.dumps(supporting, ensure_ascii=False),
                    ),
                },
            ],
            temperature=0.5,
            max_tokens=2048,
        )
        payload = extract_json(raw)
        if not isinstance(payload, dict):
            raise ValueError("User simulator response must be a JSON object.")
        return UserFeedback(
            type=str(payload.get("type", "revise")),
            reason=str(payload.get("reason", "")),
            feedback=str(payload.get("feedback", "")),
            evidence=list(payload.get("evidence", [])),
        )

    def diagnostics(self) -> dict[str, int]:
        return self.llm.diagnostics()
