"""Determinism tests for the synthetic debt-collection call generator."""

from src.generator import generate_calls


def test_generator_same_seed_gives_identical_output() -> None:
    """Generating calls with the same seed must produce byte-for-byte identical Calls."""
    first_run = generate_calls(count=250, seed=2026)
    second_run = generate_calls(count=250, seed=2026)

    assert len(first_run) == 250
    assert first_run == second_run
