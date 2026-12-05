"""Tests for independent policy rules, held-out adversarial fixture, and pipeline."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.models import Call, RuleConfig, Turn
from src.pipeline import AuditPipeline, PipelineConfig, evaluate_adversarial_fixture
from src.report import build_report, format_report
from src.rules import RULE_REGISTRY, load_rules_config
from src.rules.implementations import CallTimeWindowRule

ADVERSARIAL_FIXTURE = Path(__file__).parent / "fixtures" / "adversarial_calls.json"


def test_rules_module_has_no_generator_dependency() -> None:
    """Rules must remain completely independent of src/generator.py."""
    rules_dir = Path(__file__).resolve().parent.parent / "src" / "rules"
    for py_file in rules_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "generator" not in source


def test_adversarial_fixture_held_out_precision_and_recall() -> None:
    """Held-out 40-call adversarial fixture (5 per rule) achieves clean precision and recall."""
    raw = json.loads(ADVERSARIAL_FIXTURE.read_text(encoding="utf-8"))
    assert len(raw) == 40

    rule_ids = [cfg.id for cfg in load_rules_config() if cfg.enabled]
    assert len(rule_ids) == 8

    results, elapsed = evaluate_adversarial_fixture(ADVERSARIAL_FIXTURE)
    report = build_report(results, duration_seconds=elapsed, rule_ids=rule_ids)

    assert report.total_calls == 40
    assert report.violating_calls == 24
    for rid in rule_ids:
        metrics = report.per_rule[rid]
        assert metrics.true_positives == 3
        assert metrics.false_positives == 0
        assert metrics.false_negatives == 0
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0


def test_pipeline_multiprocessing_and_sqlite_storage(tmp_path: Path) -> None:
    """Pipeline processes calls in parallel workers and persists calls and violations to SQLite."""
    db_path = tmp_path / "test_audit.db"
    config = PipelineConfig(num_calls=200, seed=99, workers=2, chunk_size=50, db_path=db_path)
    results, elapsed = AuditPipeline(config).run()

    assert len(results) == 200
    assert elapsed > 0.0

    rule_ids = list(RULE_REGISTRY.keys())
    report = build_report(results, duration_seconds=elapsed, rule_ids=rule_ids)
    assert report.p50_latency_ms <= report.p95_latency_ms <= report.p99_latency_ms

    rendered = format_report(report, title="Unit Test Pipeline")
    assert "Unit Test Pipeline" in rendered
    assert "MICRO TOTAL" in rendered

    conn = sqlite3.connect(db_path)
    try:
        call_count = conn.execute("SELECT COUNT(*) FROM audited_calls").fetchone()[0]
        viol_count = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
    finally:
        conn.close()

    assert call_count == 200
    assert viol_count == report.total_violations


def test_rule_params_from_config_drive_evaluation() -> None:
    """Rule behavior is driven by RuleConfig params rather than hardcoded thresholds."""
    tz = ZoneInfo("America/New_York")
    call = Call(
        call_id="param-check-01",
        started_at=datetime(2026, 7, 1, 9, 30, 0, tzinfo=tz),
        timezone="America/New_York",
        turns=[
            Turn(
                speaker="agent",
                text="Hello, I am an AI assistant.",
                timestamp=datetime(2026, 7, 1, 9, 30, 0, tzinfo=tz),
            )
        ],
    )

    default_rule = CallTimeWindowRule(
        RuleConfig(
            id="CALL_TIME_WINDOW",
            severity="high",
            params={"start_hour": 8, "end_hour": 19},
        )
    )
    strict_rule = CallTimeWindowRule(
        RuleConfig(
            id="CALL_TIME_WINDOW",
            severity="high",
            params={"start_hour": 10, "end_hour": 12},
        )
    )

    assert default_rule.evaluate(call) == []
    assert len(strict_rule.evaluate(call)) == 1
