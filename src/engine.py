"""Streaming deterministic rule engine (one call at a time, no global state)."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.models import Call, Violation
from src.rules import RULE_REGISTRY, Rule, build_rules, load_rules_config


class AuditResult(BaseModel):
    """Result of auditing a single Call through the streaming rule engine."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    violations: list[Violation] = Field(default_factory=list)
    ground_truth: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)


class RuleEngine:
    """Stateless streaming policy engine evaluating one Call at a time."""

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules: tuple[Rule, ...] = tuple(rules)

    @classmethod
    def from_yaml(cls, rules_path: Path | str | None = None) -> RuleEngine:
        """Construct a RuleEngine from rules.yaml without hardcoding rule logic."""
        configs = load_rules_config(rules_path)
        rules = build_rules(configs, RULE_REGISTRY)
        return cls(rules=rules)

    @property
    def rules(self) -> tuple[Rule, ...]:
        return self._rules

    def evaluate_call(self, call: Call) -> AuditResult:
        """Evaluate a single call against all configured rules."""
        start_ns = time.perf_counter_ns()
        violations: list[Violation] = []
        for rule in self._rules:
            violations.extend(rule.evaluate(call))
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return AuditResult(
            call_id=call.call_id,
            violations=violations,
            ground_truth=list(call.ground_truth),
            latency_ms=elapsed_ms,
        )

    def stream_evaluate(self, calls: Iterable[Call]) -> Iterator[AuditResult]:
        """Stream calls one at a time and yield AuditResult records."""
        for call in calls:
            yield self.evaluate_call(call)
