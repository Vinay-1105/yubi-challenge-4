# Submission Notes — `yubi-challenge-4`

## 1. Architecture Overview

`yubi-challenge-4` is an offline, deterministic safety and compliance auditing system for debt-collection AI voice agents, built on Python 3.12 with Pydantic v2, PyYAML, multiprocessing, and SQLite.

- **Data Contracts (`src/models.py`)**: Immutable (`frozen=True`) Pydantic models for `Turn(speaker, text, timestamp)`, `Call`, `Violation(call_id, rule_id, severity, turn_index, evidence)`, and `RuleConfig`.
- **Declarative Policy Config (`src/rules/rules.yaml`, `src/rules/loader.py`)**: All rule IDs, severities, enabled flags, and thresholds (`start_hour: 8`, `end_hour: 19`, turn limits, verification signals) live in YAML rather than engine code.
- **Independent Rules (`src/rules/implementations.py`)**: All 8 rules are implemented independently using domain-specific linguistic patterns, clause-scoped negation guards, and multi-turn conversational state machines, with zero imports or references to `src/generator.py`.
- **Streaming Rule Engine (`src/engine.py`)**: Evaluates one `Call` at a time via pure, stateless `Rule.evaluate(call)` calls with per-call nanosecond latency instrumentation.
- **Parallel Pipeline (`src/pipeline.py`)**: Distributes batches across a `multiprocessing` worker pool via bounded queues and persists audited calls and violations to indexed SQLite tables (`audited_calls`, `violations`).
- **Benchmarking & Reporting (`src/report.py`)**: Reports per-rule precision/recall, throughput (calls/sec), and p50/p95/p99 latency—separately for the 10,000 generated calls and the 40-call held-out adversarial fixture.

## 2. Synthetic Data & Held-Out Adversarial Evaluation

- **Seeded Generator (`src/generator.py`)**: Uses an isolated `random.Random(seed)` instance and fixed reference calendar dates so repeated runs emit identical transcripts. Injects ~8% violations across all 8 rules with paraphrased variants and hard-negative compliant calls.
- **Held-Out Adversarial Fixture (`tests/fixtures/adversarial_calls.json`)**: 40 hand-written transcripts (5 per rule: 3 violating, 2 compliant) covering tricky negations, boundary timestamps, PCI audio-pause wording, non-contact uses of `"stop"`/`"human"`, and UTC-to-local conversions, evaluated independently from generated data.
