"""Tests for static HTML report generation from SQLite audit storage."""

from __future__ import annotations

from pathlib import Path

from src.pipeline import AuditPipeline, PipelineConfig, evaluate_adversarial_fixture
from src.report import build_report, generate_html_report
from src.rules import load_rules_config


def test_generate_static_html_report_from_sqlite(tmp_path: Path) -> None:
    """Static report.html renders SQLite counts, severities, sample evidence, and metrics."""
    db_path = tmp_path / "audit.db"
    html_path = tmp_path / "report.html"
    rule_ids = [cfg.id for cfg in load_rules_config() if cfg.enabled]

    cfg = PipelineConfig(num_calls=300, seed=42, workers=2, chunk_size=100, db_path=db_path)
    gen_results, gen_elapsed = AuditPipeline(cfg).run()
    gen_report = build_report(gen_results, duration_seconds=gen_elapsed, rule_ids=rule_ids)

    adv_path = Path(__file__).parent / "fixtures" / "adversarial_calls.json"
    adv_results, adv_elapsed = evaluate_adversarial_fixture(adv_path)
    adv_report = build_report(adv_results, duration_seconds=adv_elapsed, rule_ids=rule_ids)

    out = generate_html_report(
        db_path,
        html_path,
        gen_report=gen_report,
        adv_report=adv_report,
    )
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "Violations by Rule" in content
    assert "Sample Violation Evidence" in content
    assert "Held-Out Adversarial Fixture" in content
    assert "<script" not in content.lower()
    assert "http://" not in content.lower()
    assert "https://" not in content.lower()
