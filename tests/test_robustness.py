"""Robustness perturbation tests against the held-out adversarial fixture."""

from __future__ import annotations

import random
import re
from pathlib import Path

from pydantic import TypeAdapter

from src.engine import RuleEngine
from src.models import Call, Turn
from src.report import build_report
from src.rules import load_rules_config

ADVERSARIAL_FIXTURE = Path(__file__).parent / "fixtures" / "adversarial_calls.json"
_FILLERS = ("um", "uh", "you know", "like", "basically")


def _perturb_text(text: str, rng: random.Random) -> str:
    """Apply ASR-like perturbations: case shifts, extra punctuation, and filler words."""
    words = text.split(" ")
    perturbed_words: list[str] = []
    for idx, word in enumerate(words):
        if idx > 0 and idx % 4 == 0:
            filler = rng.choice(_FILLERS)
            perturbed_words.append(f"{filler},")
        if rng.random() < 0.25:
            word = word + rng.choice(("...", "!!", "??", ","))
        perturbed_words.append(word)

    joined = " ".join(perturbed_words)
    # Apply random casing across whole string or alternating words.
    mode = rng.choice(("lower", "upper", "mixed"))
    if mode == "lower":
        return joined.lower()
    if mode == "upper":
        return joined.upper()
    return " ".join(
        w.upper() if i % 2 == 0 else w.lower()
        for i, w in enumerate(joined.split(" "))
    )


def perturb_calls(calls: list[Call], seed: int = 314) -> list[Call]:
    """Return perturbed copies of input calls without mutating originals."""
    rng = random.Random(seed)
    out: list[Call] = []
    for call in calls:
        new_turns = [
            Turn(
                speaker=t.speaker,
                text=_perturb_text(t.text, rng),
                timestamp=t.timestamp,
            )
            for t in call.turns
        ]
        out.append(
            Call(
                call_id=call.call_id,
                started_at=call.started_at,
                timezone=call.timezone,
                turns=new_turns,
                ground_truth=list(call.ground_truth),
                metadata=dict(call.metadata),
            )
        )
    return out


def test_adversarial_perturbation_recall_report() -> None:
    """Measure and report recall change under case, punctuation, and filler perturbations."""
    calls = TypeAdapter(list[Call]).validate_json(
        ADVERSARIAL_FIXTURE.read_text(encoding="utf-8")
    )
    perturbed = perturb_calls(calls, seed=314)

    engine = RuleEngine.from_yaml()
    rule_ids = [cfg.id for cfg in load_rules_config() if cfg.enabled]

    base_results = list(engine.stream_evaluate(calls))
    pert_results = list(engine.stream_evaluate(perturbed))

    base_report = build_report(base_results, duration_seconds=0.01, rule_ids=rule_ids)
    pert_report = build_report(pert_results, duration_seconds=0.01, rule_ids=rule_ids)

    print("\n--- Perturbation Robustness Report (Adversarial Fixture: 40 calls) ---")
    print(f"{'Rule ID':<28} {'Base Rec':>10} {'Pert Rec':>10} {'Delta':>10} {'Pert Prec':>10}")
    for rid in rule_ids:
        b = base_report.per_rule[rid]
        p = pert_report.per_rule[rid]
        delta = p.recall - b.recall
        print(f"{rid:<28} {b.recall:>9.2%} {p.recall:>9.2%} {delta:>+9.2%} {p.precision:>9.2%}")

    misses = []
    for orig, p_res in zip(perturbed, pert_results, strict=True):
        pred = {v.rule_id for v in p_res.violations}
        exp = set(orig.ground_truth)
        if pred != exp:
            misses.append((orig.call_id, sorted(exp), sorted(pred)))
            print(f"MISS {orig.call_id}: expected={sorted(exp)} predicted={sorted(pred)}")
            for t in orig.turns:
                print(f"  [{t.speaker}] {t.text}")

    assert pert_report.total_calls == 40
    assert len(base_results) == len(pert_results)
    # Verify Violation.evidence quotes original unnormalized text rather than lowercased/stripped text.
    for orig, p_res in zip(perturbed, pert_results, strict=True):
        for v in p_res.violations:
            if v.rule_id != "CALL_TIME_WINDOW" and v.turn_index is not None and orig.turns:
                assert v.evidence in orig.turns[v.turn_index].text or v.evidence.endswith("...")
