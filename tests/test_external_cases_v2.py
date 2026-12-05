"""Validation tests for 10 unseen external cases (external_cases_v2.json)."""

from __future__ import annotations

from pathlib import Path

from src.pipeline import evaluate_adversarial_fixture
from src.report import build_report
from src.rules import load_rules_config

EXTERNAL_V2_FIXTURE = Path(__file__).parent / "fixtures" / "external_cases_v2.json"


def test_external_cases_v2_pass_after_general_fixes() -> None:
    """All 10 unseen multi-turn/synonym cases match ground truth cleanly."""
    rule_ids = [cfg.id for cfg in load_rules_config() if cfg.enabled]
    results, elapsed = evaluate_adversarial_fixture(EXTERNAL_V2_FIXTURE)
    assert len(results) == 10

    for res in results:
        predicted = {v.rule_id for v in res.violations}
        expected = set(res.ground_truth)
        assert predicted == expected, (
            f"External v2 case {res.call_id} mismatch: predicted={predicted}, expected={expected}"
        )

    report = build_report(results, duration_seconds=elapsed, rule_ids=rule_ids)
    assert all(m.precision == 1.0 and m.recall == 1.0 for m in report.per_rule.values())
