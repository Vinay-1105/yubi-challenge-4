# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Vinay Gore
**Institution & Roll Identifier:** VIT Bhopal University | 23BSA10003
**GitHub Repository Link:** https://github.com/Vinay-1105/yubi-challenge-4
**Target Commit Hash:** 4dbdf49907a142befcc5ba21e807c78c5ce6a2b0 (code commit; later commits change only documentation and packaging)

## 1. Problem Definition
A collections voice agent makes about 100,000 calls a day, too many for human review. The system audits every call against eight policy invariants (AI disclosure, recording notice, identity check before debt disclosure, calling hours, honoring stop requests, human escalation, no threats, no third-party disclosure) and reports violations with quoted evidence and measured error rates.

## 2. Solution Approach with Use Case
Reviewer's view:
1. Transcripts (speaker, text, timestamp) enter a queue.
2. Workers audit each call against rules in `rules.yaml`.
3. Violations (rule, severity, turn, evidence) go to SQLite.
4. A report shows per-rule precision/recall, throughput, latency and a static `report.html`.
5. One Docker command reproduces this in under a minute.

Trade-off: deterministic rules instead of an LLM judge as the primary check. They are reproducible, offline, a few milliseconds per call and give exact evidence, but are brittle to unseen wording (sections 6–7). Thresholds live in YAML, so policy changes need no code change.

## 3. User Interface Design
`report.html` is a self-contained static page (no server or external scripts) with violations by rule and severity, sample evidence and metrics.

## 4. System Architecture & Technical Approach
Each rule is a pure function `audit(call) -> violations` over per-call state: an `identity_verified` flag, stop-request turn, 2-turn escalation deadline and customer-local call time. A shared normalizer (NFKC, lowercase, punctuation collapse, filler removal) keeps offset maps so evidence quotes the original text. Negation is clause-scoped ("we will not contact your employer" is compliant). A spawn-based multiprocessing pool with bounded queues gives backpressure; results go to WAL-mode SQLite. Calls are independent and CPU-light, so the workload parallelises cleanly.

## 5. Invariants, Concurrency & Edge Conditions
- The engine is deterministic and never mutates input.
- Parallel output equals sequential output (2,000 calls).
- Zero false positives on 1,000 clean calls.
- Call window is [08:00, 19:00) customer-local, end exclusive.
- Edge cases tested: empty call, one turn, missing timestamps, 5,000 turns, non-ASCII, negation, UTC offsets, 07:59 and 19:00.
- 66 automated tests pass.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker on Windows/WSL2, i5-1235U (12 logical cores), 3.66 GiB RAM, Python 3.12; synthetic seeded data (~7.8% violating calls).
- 10,000 calls: 1,081 calls/s; p50 5.9 ms, p95 9.6 ms, p99 16.4 ms. 100,000 calls/day is about 1.2 calls/s.

100% precision/recall on generated data is circular (the same author wrote the generator and the rules). Better signals:
- Independent cases, first contact, before any fix: 8/12 and 5/10 correct.
- Perturbation test (case, punctuation, fillers) on 40 calls: recall dropped to 33% before normalization and is 100% after; precision is 100% on 7 of 8 rules and 75% on NO_THREATS (one known false positive). The normalizer targets these perturbations, so this is not general robustness.

## 7. Trade-Off Analysis & Scalability Limits
- Regex rules are fast and explainable but miss new wording.
- Normalization cut throughput about 5x (~5,000 to ~1,100 calls/s).
- Single-call scope: no cross-call policies. Speaker labels are assumed correct.
- At 10x (~1M calls/day) CPU is fine; the bottlenecks are the single SQLite writer and rule coverage. Remedy: queue plus stateless workers, Postgres/ClickHouse sink, LLM-judge fallback on low-confidence or sampled calls, and a human-labelled evaluation set.

## 8. AI Assistance Audit Log
Tools: Google Antigravity (Gemini 3 Pro) for code; Claude (Claude Sonnet 5.5) for planning and review.
1. **Circular evaluation:** the AI wrote generator, rules and "held-out" fixture together and scored 100%. Fix: independent cases; reported first-contact accuracy.
2. **Missed patterns on independent cases:** "workplace" (threat), "amount due" without a currency sign (identity), "owes" (third party); "noted that... goodbye" falsely flagged as ignoring a stop request. Fixed the rules, not the test expectations.
3. **Fragile matching:** punctuation inside phrases ("date of. birth") broke multi-word regexes, dropping precision to 17%. Fixed with general normalization, not per-case patches.
