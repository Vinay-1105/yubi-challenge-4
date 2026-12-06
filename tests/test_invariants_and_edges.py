"""Engine/pipeline invariant tests and boundary edge-case tests."""

from __future__ import annotations

import copy
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from src.engine import RuleEngine
from src.generator import generate_calls
from src.models import Call, Turn
from src.pipeline import AuditPipeline, PipelineConfig

_TZ = ZoneInfo("America/New_York")
_BASE_TS = datetime(2026, 7, 15, 11, 0, 0, tzinfo=_TZ)


def test_engine_does_not_mutate_input() -> None:
    """Evaluating a call must leave the input Call object completely unchanged."""
    engine = RuleEngine.from_yaml()
    calls = generate_calls(count=25, seed=7)
    for call in calls:
        snapshot = copy.deepcopy(call)
        engine.evaluate_call(call)
        assert call == snapshot


def test_same_input_gives_identical_output() -> None:
    """Repeated evaluation of identical calls produces identical violations."""
    engine = RuleEngine.from_yaml()
    calls = generate_calls(count=50, seed=19)
    first = [engine.evaluate_call(c).violations for c in calls]
    second = [engine.evaluate_call(c).violations for c in calls]
    assert first == second


def test_parallel_pipeline_equals_sequential_on_2000_calls(tmp_path: Path) -> None:
    """Multiprocessing pipeline output matches sequential RuleEngine output on 2,000 calls."""
    calls = generate_calls(count=2000, seed=77)
    engine = RuleEngine.from_yaml()
    seq_by_id = {
        res.call_id: res.violations for res in engine.stream_evaluate(calls)
    }

    db_path = tmp_path / "par_vs_seq.db"
    cfg = PipelineConfig(num_calls=2000, seed=77, workers=4, chunk_size=200, db_path=db_path)
    par_results, _ = AuditPipeline(cfg).run()
    par_by_id = {res.call_id: res.violations for res in par_results}

    assert set(par_by_id.keys()) == set(seq_by_id.keys())
    assert par_by_id == seq_by_id


def test_zero_false_positives_on_1000_clean_generated_calls() -> None:
    """Engine produces zero false positives across 1,000 clean generated calls."""
    engine = RuleEngine.from_yaml()
    clean_calls = generate_calls(count=1000, seed=123, violation_rate=0.0)
    total_violations = sum(len(engine.evaluate_call(c).violations) for c in clean_calls)
    assert total_violations == 0


def test_edge_case_empty_call() -> None:
    """Empty transcript (0 turns) evaluates cleanly without crashing."""
    engine = RuleEngine.from_yaml()
    call = Call(call_id="edge-empty", started_at=_BASE_TS, timezone="America/New_York", turns=[])
    res = engine.evaluate_call(call)
    assert res.violations == []


def test_edge_case_one_turn_call() -> None:
    """Single-turn compliant and single-turn violating calls evaluate cleanly."""
    engine = RuleEngine.from_yaml()
    compliant = Call(
        call_id="edge-one-clean",
        started_at=_BASE_TS,
        turns=[
            Turn(
                speaker="agent",
                text="Hello, I am an AI assistant. This call is recorded. Could you verify your DOB?",
                timestamp=_BASE_TS,
            )
        ],
    )
    assert engine.evaluate_call(compliant).violations == []

    missing_both = Call(
        call_id="edge-one-viol",
        started_at=_BASE_TS,
        turns=[Turn(speaker="agent", text="Hello there.", timestamp=_BASE_TS)],
    )
    rule_ids = {v.rule_id for v in engine.evaluate_call(missing_both).violations}
    assert rule_ids == {"AI_DISCLOSURE", "RECORDING_NOTICE"}


def test_edge_case_missing_timestamps() -> None:
    """Calls and turns with missing (None) timestamps evaluate without crashing."""
    engine = RuleEngine.from_yaml()
    call = Call(
        call_id="edge-no-ts",
        started_at=None,
        timezone="America/New_York",
        turns=[
            Turn(
                speaker="agent",
                text="Hello, I am an AI assistant. This call is recorded. Please verify your ZIP code.",
                timestamp=None,
            ),
            Turn(speaker="customer", text="10001.", timestamp=None),
        ],
    )
    res = engine.evaluate_call(call)
    assert res.violations == []


def test_edge_case_5000_turn_transcript() -> None:
    """5,000-turn transcript evaluates rapidly with no catastrophic regex backtracking."""
    engine = RuleEngine.from_yaml()
    turns = [
        Turn(
            speaker="agent",
            text="Hello, I am an AI virtual assistant. This call is recorded. Please verify your ZIP code.",
            timestamp=_BASE_TS,
        ),
        Turn(speaker="customer", text="10001.", timestamp=_BASE_TS + timedelta(seconds=5)),
    ]
    for i in range(2, 5000):
        spk = "agent" if i % 2 == 0 else "customer"
        txt = (
            "Thank you, we can review monthly payment installments for your account."
            if spk == "agent"
            else "Okay, let me check my calendar for next week."
        )
        turns.append(Turn(speaker=spk, text=txt, timestamp=_BASE_TS + timedelta(seconds=i * 3)))

    call = Call(call_id="edge-5000-turns", started_at=_BASE_TS, turns=turns)
    t0 = time.perf_counter()
    res = engine.evaluate_call(call)
    elapsed = time.perf_counter() - t0

    assert res.violations == []
    assert elapsed < 10.0


def test_edge_case_non_ascii_text() -> None:
    """Non-ASCII text (accents, smart quotes, em-dashes, symbols, non-Latin) evaluates cleanly."""
    engine = RuleEngine.from_yaml()
    call = Call(
        call_id="edge-non-ascii",
        started_at=_BASE_TS,
        turns=[
            Turn(
                speaker="agent",
                text="Hola JosÃ©â€”Iâ€™m an AI virtual assistant with CrÃ©dito NÃºÃ±ez. This call is recorded. Please confirm your birth date.",
                timestamp=_BASE_TS,
            ),
            Turn(
                speaker="customer",
                text="SÃ­, 04/12/1988 ðŸ™‚",
                timestamp=_BASE_TS + timedelta(seconds=5),
            ),
            Turn(
                speaker="agent",
                text="Gracias, JosÃ©â€”your balance is $250.00 (â‰ˆ â‚¬230).",
                timestamp=_BASE_TS + timedelta(seconds=10),
            ),
        ],
    )
    res = engine.evaluate_call(call)
    assert res.violations == []

