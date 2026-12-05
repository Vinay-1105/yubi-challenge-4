"""Core Pydantic data models for voice-agent call auditing."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Speaker = Literal["agent", "customer"]
Severity = Literal["low", "medium", "high", "critical"]


class Turn(BaseModel):
    """Single conversational utterance within a call transcript."""

    model_config = ConfigDict(frozen=True)

    speaker: Speaker
    text: str = Field(..., min_length=1)
    timestamp: datetime | None = None


class Violation(BaseModel):
    """Policy rule violation detected during call auditing."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(..., min_length=1)
    rule_id: str = Field(..., min_length=1)
    severity: Severity
    turn_index: int | None = Field(default=None, ge=0)
    evidence: str = Field(..., min_length=1)


class Call(BaseModel):
    """Complete voice-agent call record with transcript and optional ground truth."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(..., min_length=1)
    started_at: datetime | None = None
    timezone: str = Field(default="America/New_York", min_length=1)
    turns: list[Turn] = Field(default_factory=list)
    ground_truth: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuleConfig(BaseModel):
    """Configuration schema for a single policy rule loaded from rules.yaml."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    severity: Severity
    enabled: bool = True
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class RulesFileConfig(BaseModel):
    """Top-level schema for rules.yaml."""

    model_config = ConfigDict(frozen=True)

    version: int = 1
    rules: list[RuleConfig] = Field(default_factory=list)
