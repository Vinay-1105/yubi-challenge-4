"""Audit reporting: per-rule precision/recall, throughput, latency percentiles, and static HTML."""

from __future__ import annotations

import html
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.engine import AuditResult


class RuleMetrics(BaseModel):
    """Confusion-matrix counts and precision/recall metrics for one policy rule."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    false_negatives: int = Field(default=0, ge=0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)


class AuditReport(BaseModel):
    """Summary metrics for an end-to-end audit run."""

    model_config = ConfigDict(frozen=True)

    total_calls: int = Field(ge=0)
    violating_calls: int = Field(ge=0)
    total_violations: int = Field(ge=0)
    duration_seconds: float = Field(ge=0.0)
    throughput_calls_per_sec: float = Field(ge=0.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    p99_latency_ms: float = Field(ge=0.0)
    per_rule: dict[str, RuleMetrics] = Field(default_factory=dict)


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute percentile using linear interpolation on pre-sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def build_report(
    results: Sequence[AuditResult],
    *,
    duration_seconds: float,
    rule_ids: Sequence[str],
) -> AuditReport:
    """Compute per-rule precision/recall and latency percentiles from audit results."""
    counts: dict[str, list[int]] = {rid: [0, 0, 0] for rid in rule_ids}
    violating_calls = 0
    total_violations = 0
    latencies: list[float] = []

    for res in results:
        latencies.append(res.latency_ms)
        if res.violations:
            violating_calls += 1
        total_violations += len(res.violations)

        predicted = {v.rule_id for v in res.violations}
        expected = set(res.ground_truth)

        for rid in rule_ids:
            in_pred = rid in predicted
            in_exp = rid in expected
            if in_pred and in_exp:
                counts[rid][0] += 1
            elif in_pred and not in_exp:
                counts[rid][1] += 1
            elif not in_pred and in_exp:
                counts[rid][2] += 1

    per_rule: dict[str, RuleMetrics] = {}
    for rid in rule_ids:
        tp, fp, fn = counts[rid]
        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 1.0 if fn == 0 else 0.0

        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

        per_rule[rid] = RuleMetrics(
            rule_id=rid,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
        )

    sorted_latencies = sorted(latencies)
    total_calls = len(results)
    throughput = total_calls / duration_seconds if duration_seconds > 0 else 0.0

    return AuditReport(
        total_calls=total_calls,
        violating_calls=violating_calls,
        total_violations=total_violations,
        duration_seconds=duration_seconds,
        throughput_calls_per_sec=throughput,
        p50_latency_ms=_percentile(sorted_latencies, 50.0),
        p95_latency_ms=_percentile(sorted_latencies, 95.0),
        p99_latency_ms=_percentile(sorted_latencies, 99.0),
        per_rule=per_rule,
    )


def format_report(report: AuditReport, title: str = "Audit Report") -> str:
    """Format an AuditReport into a human-readable CLI summary table."""
    lines = [
        f"=== {title} ===",
        f"Calls audited      : {report.total_calls:,}",
        f"Flagged calls      : {report.violating_calls:,}",
        f"Total violations   : {report.total_violations:,}",
        f"Elapsed time       : {report.duration_seconds:.3f} s",
        f"Throughput         : {report.throughput_calls_per_sec:,.1f} calls/sec",
        (
            "Latency (ms)       : "
            f"p50={report.p50_latency_ms:.4f}  "
            f"p95={report.p95_latency_ms:.4f}  "
            f"p99={report.p99_latency_ms:.4f}"
        ),
        "",
        f"{'Rule ID':<28} {'TP':>5} {'FP':>5} {'FN':>5} {'Precision':>10} {'Recall':>10}",
        "-" * 68,
    ]

    total_tp = total_fp = total_fn = 0
    for rid, m in report.per_rule.items():
        total_tp += m.true_positives
        total_fp += m.false_positives
        total_fn += m.false_negatives
        lines.append(
            f"{rid:<28} {m.true_positives:>5} {m.false_positives:>5} "
            f"{m.false_negatives:>5} {m.precision:>9.2%} {m.recall:>9.2%}"
        )

    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    lines.extend(
        [
            "-" * 68,
            f"{'MICRO TOTAL':<28} {total_tp:>5} {total_fp:>5} {total_fn:>5} "
            f"{micro_prec:>9.2%} {micro_rec:>9.2%}",
        ]
    )
    return "\n".join(lines)


def _render_metrics_rows(report: AuditReport) -> str:
    rows = []
    for rid, m in report.per_rule.items():
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(rid)}</code></td>"
            f"<td>{m.true_positives}</td>"
            f"<td>{m.false_positives}</td>"
            f"<td>{m.false_negatives}</td>"
            f"<td>{m.precision:.2%}</td>"
            f"<td>{m.recall:.2%}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def generate_html_report(
    db_path: Path,
    output_path: Path,
    *,
    gen_report: AuditReport,
    adv_report: AuditReport | None = None,
    samples_per_rule: int = 3,
) -> Path:
    """Query SQLite audit storage and render a self-contained static HTML report."""
    conn = sqlite3.connect(db_path)
    try:
        total_db_calls = conn.execute("SELECT COUNT(*) FROM audited_calls").fetchone()[0]
        db_latencies = [
            row[0]
            for row in conn.execute("SELECT latency_ms FROM audited_calls ORDER BY latency_ms ASC")
        ]
        by_rule_sev = conn.execute(
            """
            SELECT rule_id, severity, COUNT(*) AS cnt
            FROM violations
            GROUP BY rule_id, severity
            ORDER BY cnt DESC, rule_id ASC
            """
        ).fetchall()
        by_sev = conn.execute(
            """
            SELECT severity, COUNT(*) AS cnt
            FROM violations
            GROUP BY severity
            ORDER BY cnt DESC
            """
        ).fetchall()
        sample_rows = conn.execute(
            """
            SELECT rule_id, severity, call_id, turn_index, evidence
            FROM (
                SELECT
                    rule_id,
                    severity,
                    call_id,
                    turn_index,
                    evidence,
                    ROW_NUMBER() OVER (PARTITION BY rule_id ORDER BY id ASC) AS rn
                FROM violations
            )
            WHERE rn <= ?
            ORDER BY rule_id ASC, rn ASC
            """,
            (samples_per_rule,),
        ).fetchall()
    finally:
        conn.close()

    db_p50 = _percentile(db_latencies, 50.0)
    db_p95 = _percentile(db_latencies, 95.0)
    db_p99 = _percentile(db_latencies, 99.0)

    sev_badges = "".join(
        f'<span class="badge badge-{html.escape(sev)}">{html.escape(sev.upper())}: {cnt:,}</span>'
        for sev, cnt in by_sev
    )

    rule_sev_rows = "\n".join(
        "<tr>"
        f"<td><code>{html.escape(rid)}</code></td>"
        f'<td><span class="badge badge-{html.escape(sev)}">{html.escape(sev)}</span></td>'
        f"<td>{cnt:,}</td>"
        "</tr>"
        for rid, sev, cnt in by_rule_sev
    )

    evidence_rows = "\n".join(
        "<tr>"
        f"<td><code>{html.escape(rid)}</code></td>"
        f'<td><span class="badge badge-{html.escape(sev)}">{html.escape(sev)}</span></td>'
        f"<td><code>{html.escape(call_id)}</code></td>"
        f"<td>{'-' if turn_idx is None else turn_idx}</td>"
        f"<td>{html.escape(evidence)}</td>"
        "</tr>"
        for rid, sev, call_id, turn_idx, evidence in sample_rows
    )

    adv_section = ""
    if adv_report is not None:
        adv_section = f"""
        <section class="card">
          <h2>Held-Out Adversarial Fixture ({adv_report.total_calls} calls)</h2>
          <p class="meta">
            Flagged: <strong>{adv_report.violating_calls}</strong> |
            Violations: <strong>{adv_report.total_violations}</strong> |
            Throughput: <strong>{adv_report.throughput_calls_per_sec:,.1f} calls/sec</strong> |
            Latency (p50/p95/p99): <strong>{adv_report.p50_latency_ms:.3f} / {adv_report.p95_latency_ms:.3f} / {adv_report.p99_latency_ms:.3f} ms</strong>
          </p>
          <table>
            <thead><tr><th>Rule ID</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr></thead>
            <tbody>{_render_metrics_rows(adv_report)}</tbody>
          </table>
        </section>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>yubi-challenge-4 — Voice Agent Safety Audit Report</title>
  <style>
    :root {{
      --bg: #0f172a; --surface: #1e293b; --border: #334155;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
      --critical: #ef4444; --high: #f97316; --medium: #eab308; --low: #22c55e;
    }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 2rem; line-height: 1.5; }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    h1, h2 {{ margin-top: 0; color: #f8fafc; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
    .kpi, .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1.1rem 1.25rem; margin-bottom: 1.5rem; }}
    .kpi {{ margin-bottom: 0; }}
    .kpi .label {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .kpi .value {{ font-size: 1.55rem; font-weight: 700; color: var(--accent); margin-top: 0.25rem; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 0.55rem 0.7rem; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    code {{ background: #0b1220; padding: 0.12rem 0.35rem; border-radius: 4px; font-size: 0.85em; }}
    .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; margin-right: 0.4rem; color: #0f172a; }}
    .badge-critical {{ background: var(--critical); color: #fff; }}
    .badge-high {{ background: var(--high); color: #fff; }}
    .badge-medium {{ background: var(--medium); }}
    .badge-low {{ background: var(--low); }}
  </style>
</head>
<body>
  <div class="container">
    <h1>yubi-challenge-4: Voice Agent Safety Audit Report</h1>
    <p class="meta">Source SQLite database: <code>{html.escape(str(db_path))}</code> ({total_db_calls:,} persisted calls)</p>

    <div class="grid">
      <div class="kpi"><div class="label">Calls Audited</div><div class="value">{gen_report.total_calls:,}</div></div>
      <div class="kpi"><div class="label">Flagged Calls</div><div class="value">{gen_report.violating_calls:,}</div></div>
      <div class="kpi"><div class="label">Throughput</div><div class="value">{gen_report.throughput_calls_per_sec:,.1f} /s</div></div>
      <div class="kpi"><div class="label">Latency p50 / p95 / p99</div><div class="value">{db_p50:.3f} / {db_p95:.3f} / {db_p99:.3f} ms</div></div>
    </div>

    <section class="card" style="margin-top: 1.5rem;">
      <h2>Violations by Rule &amp; Severity (from SQLite)</h2>
      <p>{sev_badges}</p>
      <table>
        <thead><tr><th>Rule ID</th><th>Severity</th><th>Violation Count</th></tr></thead>
        <tbody>{rule_sev_rows}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Generated Dataset Metrics ({gen_report.total_calls:,} calls)</h2>
      <p class="meta">Elapsed: <strong>{gen_report.duration_seconds:.3f} s</strong> | Total Violations: <strong>{gen_report.total_violations:,}</strong></p>
      <table>
        <thead><tr><th>Rule ID</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr></thead>
        <tbody>{_render_metrics_rows(gen_report)}</tbody>
      </table>
    </section>

    {adv_section}

    <section class="card">
      <h2>Sample Violation Evidence (from SQLite)</h2>
      <table>
        <thead><tr><th>Rule ID</th><th>Severity</th><th>Call ID</th><th>Turn</th><th>Evidence</th></tr></thead>
        <tbody>{evidence_rows}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
