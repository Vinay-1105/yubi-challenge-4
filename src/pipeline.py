"""Multiprocessing audit pipeline with worker pool, queues, and SQLite storage."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sqlite3
import sys
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from src.engine import AuditResult, RuleEngine
from src.generator import iter_calls
from src.models import Call
from src.report import AuditReport, build_report, format_report, generate_html_report
from src.rules import DEFAULT_RULES_PATH, load_rules_config

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS audited_calls (
    call_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    timezone TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    ground_truth_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    turn_index INTEGER,
    evidence TEXT NOT NULL,
    FOREIGN KEY (call_id) REFERENCES audited_calls (call_id)
);

CREATE INDEX IF NOT EXISTS idx_violations_call_id ON violations (call_id);
CREATE INDEX IF NOT EXISTS idx_violations_rule_id ON violations (rule_id);
"""

_DEFAULT_ADVERSARIAL_PATH = Path("tests/fixtures/adversarial_calls.json")


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the multiprocessing audit pipeline."""

    num_calls: int = 10_000
    seed: int = 42
    violation_rate: float = 0.08
    workers: int | None = None
    chunk_size: int = 250
    rules_path: Path = DEFAULT_RULES_PATH
    db_path: Path = Path("audit_results.db")


def _worker_loop(
    task_queue: mp.Queue[list[Call] | None],
    result_queue: mp.Queue[list[tuple[Call, AuditResult]] | Exception | None],
    rules_path_str: str,
) -> None:
    """Worker process entrypoint: evaluates Call batches with a local RuleEngine."""
    try:
        engine = RuleEngine.from_yaml(rules_path_str)
        while True:
            batch = task_queue.get()
            if batch is None:
                result_queue.put(None)
                break
            evaluated = [(call, engine.evaluate_call(call)) for call in batch]
            result_queue.put(evaluated)
    except Exception as exc:  # pragma: no cover - surfaced to coordinator
        result_queue.put(exc)


def _chunked(calls: Iterable[Call], chunk_size: int) -> Iterable[list[Call]]:
    batch: list[Call] = []
    for call in calls:
        batch.append(call)
        if len(batch) >= chunk_size:
            yield batch
            batch = []
    if batch:
        yield batch


class AuditPipeline:
    """Orchestrates parallel call auditing across a multiprocessing pool and SQLite."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def init_storage(self, conn: sqlite3.Connection | None = None) -> sqlite3.Connection:
        """Initialize the SQLite database schema and return an open connection."""
        if conn is None:
            self.config.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.config.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(SQLITE_SCHEMA)
        conn.commit()
        return conn

    def run(self, calls: Iterable[Call] | None = None) -> tuple[list[AuditResult], float]:
        """Audit calls across worker processes via queues and persist results to SQLite."""
        worker_count = self.config.workers or max(1, min(8, os.cpu_count() or 2))
        call_stream = (
            calls
            if calls is not None
            else iter_calls(
                count=self.config.num_calls,
                seed=self.config.seed,
                violation_rate=self.config.violation_rate,
            )
        )

        ctx = mp.get_context("spawn")
        task_queue: mp.Queue[list[Call] | None] = ctx.Queue(maxsize=worker_count * 4)
        result_queue: mp.Queue[list[tuple[Call, AuditResult]] | Exception | None] = ctx.Queue()

        workers = [
            ctx.Process(
                target=_worker_loop,
                args=(task_queue, result_queue, str(self.config.rules_path)),
            )
            for _ in range(worker_count)
        ]

        start_ts = time.perf_counter()
        for proc in workers:
            proc.start()

        producer_error: list[BaseException] = []

        def _produce() -> None:
            try:
                for batch in _chunked(call_stream, self.config.chunk_size):
                    task_queue.put(batch)
            except BaseException as exc:  # pragma: no cover
                producer_error.append(exc)
            finally:
                for _ in range(worker_count):
                    task_queue.put(None)

        producer = threading.Thread(target=_produce, daemon=True)
        producer.start()

        conn = self.init_storage()
        results: list[AuditResult] = []
        finished_workers = 0

        try:
            conn.execute("DELETE FROM violations;")
            conn.execute("DELETE FROM audited_calls;")
            conn.commit()

            while finished_workers < worker_count:
                item = result_queue.get()
                if item is None:
                    finished_workers += 1
                    continue
                if isinstance(item, Exception):
                    raise RuntimeError(f"Worker process failed: {item}") from item

                call_rows = []
                violation_rows = []
                for call, res in item:
                    results.append(res)
                    call_rows.append(
                        (
                            call.call_id,
                            call.started_at.isoformat() if call.started_at is not None else "",
                            call.timezone,
                            res.latency_ms,
                            json.dumps(res.ground_truth),
                        )
                    )
                    for v in res.violations:
                        violation_rows.append(
                            (
                                v.call_id,
                                v.rule_id,
                                v.severity,
                                v.turn_index,
                                v.evidence,
                            )
                        )

                with conn:
                    conn.executemany(
                        """
                        INSERT INTO audited_calls (
                            call_id, started_at, timezone, latency_ms, ground_truth_json
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        call_rows,
                    )
                    if violation_rows:
                        conn.executemany(
                            """
                            INSERT INTO violations (
                                call_id, rule_id, severity, turn_index, evidence
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            violation_rows,
                        )
        finally:
            producer.join(timeout=5.0)
            for proc in workers:
                proc.join(timeout=5.0)
                if proc.is_alive():  # pragma: no cover
                    proc.terminate()
            conn.close()

        if producer_error:
            raise producer_error[0]

        elapsed = time.perf_counter() - start_ts
        return results, elapsed


def evaluate_adversarial_fixture(
    fixture_path: Path,
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> tuple[list[AuditResult], float]:
    """Evaluate a held-out JSON fixture of Call transcripts sequentially."""
    raw_text = fixture_path.read_text(encoding="utf-8")
    calls = TypeAdapter(list[Call]).validate_json(raw_text)
    engine = RuleEngine.from_yaml(rules_path)
    start_ts = time.perf_counter()
    results = list(engine.stream_evaluate(calls))
    elapsed = time.perf_counter() - start_ts
    return results, elapsed


def run_audit_and_report(
    config: PipelineConfig,
    *,
    adversarial_path: Path | None = _DEFAULT_ADVERSARIAL_PATH,
) -> tuple[AuditReport, AuditReport | None]:
    """Execute the synthetic pipeline and optional held-out adversarial evaluation."""
    rule_ids = [cfg.id for cfg in load_rules_config(config.rules_path) if cfg.enabled]

    gen_results, gen_elapsed = AuditPipeline(config).run()
    gen_report = build_report(
        gen_results,
        duration_seconds=gen_elapsed,
        rule_ids=rule_ids,
    )

    adv_report: AuditReport | None = None
    if adversarial_path is not None and adversarial_path.exists():
        adv_results, adv_elapsed = evaluate_adversarial_fixture(
            adversarial_path,
            rules_path=config.rules_path,
        )
        adv_report = build_report(
            adv_results,
            duration_seconds=adv_elapsed,
            rule_ids=rule_ids,
        )

    return gen_report, adv_report


def _system_specs() -> dict[str, str]:
    """Read host/container CPU model, core count, RAM, and Python version."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    ram_info = "unknown"
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_info = f"{kb / (1024 * 1024):.2f} GiB"
                break

    return {
        "cpu_model": cpu_model,
        "cores": str(os.cpu_count() or 1),
        "ram": ram_info,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def run_benchmark(
    *,
    num_calls: int = 100_000,
    worker_counts: tuple[int, ...] = (1, 2, 4, 8),
    seed: int = 42,
    db_path: Path = Path("benchmark_audit.db"),
    rules_path: Path = DEFAULT_RULES_PATH,
) -> list[tuple[int, AuditReport]]:
    """Run audit benchmark across worker counts and print hardware specs + latency/throughput."""
    specs = _system_specs()
    print("=== Container / Environment Specs ===")
    print(f"CPU Model     : {specs['cpu_model']}")
    print(f"CPU Cores     : {specs['cores']}")
    print(f"RAM           : {specs['ram']}")
    print(f"Python        : {specs['python']}")
    print(f"Platform      : {specs['platform']}")
    print()

    rule_ids = [cfg.id for cfg in load_rules_config(rules_path) if cfg.enabled]
    benchmarks: list[tuple[int, AuditReport]] = []

    print(f"=== Benchmark: {num_calls:,} Generated Calls ===")
    print(
        f"{'Workers':>7} {'Elapsed (s)':>12} {'Throughput (calls/s)':>22} "
        f"{'p50 (ms)':>10} {'p95 (ms)':>10} {'p99 (ms)':>10}"
    )
    print("-" * 76)
    for workers in worker_counts:
        cfg = PipelineConfig(
            num_calls=num_calls,
            seed=seed,
            workers=workers,
            chunk_size=500,
            db_path=db_path,
            rules_path=rules_path,
        )
        results, elapsed = AuditPipeline(cfg).run()
        report = build_report(results, duration_seconds=elapsed, rule_ids=rule_ids)
        benchmarks.append((workers, report))
        print(
            f"{workers:>7} {report.duration_seconds:>12.3f} "
            f"{report.throughput_calls_per_sec:>22,.1f} "
            f"{report.p50_latency_ms:>10.4f} {report.p95_latency_ms:>10.4f} "
            f"{report.p99_latency_ms:>10.4f}"
        )

    return benchmarks


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the audit pipeline and printing reports."""
    parser = argparse.ArgumentParser(description="AI Voice Agent Safety Audit Pipeline")
    parser.add_argument("--calls", type=int, default=10_000, help="Number of calls to audit")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic calls")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count")
    parser.add_argument(
        "--db", type=Path, default=Path("audit_results.db"), help="SQLite output path"
    )
    parser.add_argument(
        "--html", type=Path, default=Path("report.html"), help="Static HTML report output path"
    )
    parser.add_argument(
        "--no-html", action="store_true", help="Skip generating static HTML report"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 100k-call benchmark across 1, 2, 4, and 8 workers",
    )
    parser.add_argument(
        "--rules", type=Path, default=DEFAULT_RULES_PATH, help="Path to rules.yaml"
    )
    parser.add_argument(
        "--adversarial",
        type=Path,
        default=_DEFAULT_ADVERSARIAL_PATH,
        help="Optional path to held-out adversarial fixture JSON",
    )
    argv_list = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)

    if args.benchmark:
        bench_calls = args.calls if "--calls" in argv_list else 100_000
        run_benchmark(
            num_calls=bench_calls,
            seed=args.seed,
            db_path=args.db,
            rules_path=args.rules,
        )
        return 0

    config = PipelineConfig(
        num_calls=args.calls,
        seed=args.seed,
        workers=args.workers,
        db_path=args.db,
        rules_path=args.rules,
    )
    gen_report, adv_report = run_audit_and_report(
        config,
        adversarial_path=args.adversarial,
    )
    print(format_report(gen_report, title=f"Generated Calls ({args.calls:,} calls)"))
    if adv_report is not None:
        print()
        print(
            format_report(
                adv_report,
                title=f"Held-Out Adversarial Fixture ({adv_report.total_calls} calls)",
            )
        )
    if not args.no_html:
        html_out = generate_html_report(
            args.db,
            args.html,
            gen_report=gen_report,
            adv_report=adv_report,
        )
        print(f"\nStatic HTML report written to: {html_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
