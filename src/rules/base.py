"""Abstract base class for policy audit rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.models import Call, RuleConfig, Severity, Violation


class Rule(ABC):
    """Base interface that every policy rule implementation must satisfy."""

    def __init__(self, config: RuleConfig) -> None:
        self.config = config

    @property
    def rule_id(self) -> str:
        return self.config.id

    @property
    def severity(self) -> Severity:
        return self.config.severity

    @property
    def params(self) -> dict[str, Any]:
        return self.config.params

    @abstractmethod
    def evaluate(self, call: Call) -> list[Violation]:
        """Evaluate a single call and return any detected policy violations."""
        raise NotImplementedError
