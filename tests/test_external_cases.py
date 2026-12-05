"""Independent external validation cases (Step 2 & Step 3)."""

from __future__ import annotations

from pathlib import Path

from src.pipeline import evaluate_adversarial_fixture
from src.report import build_report
from src.rules import load_rules_config

EXTERNAL_FIXTURE = Path(__file__).parent / "fixtures" / "external_cases.json"


def test_external_cases_pass_after_bug_fixes() -> None:
    """All 12 independent external transcripts match ground truth without altering expectations."""
    rule_ids = [cfg.id for cfg in load_rules_config() if cfg.enabled]
    results, elapsed = evaluate_adversarial_fixture(EXTERNAL_FIXTURE)
    assert len(results) == 12

    for res in results:
        predicted = {v.rule_id for v in res.violations}
        expected = set(res.ground_truth)
        assert predicted == expected, (
            f"External case {res.call_id} mismatch: predicted={predicted}, expected={expected}"
        )

    report = build_report(results, duration_seconds=elapsed, rule_ids=rule_ids)
    assert all(m.precision == 1.0 and m.recall == 1.0 for m in report.per_rule.values())
