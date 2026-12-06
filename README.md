# yubi-challenge-4: AI Voice Agent Safety & Invariant Verification

## Quickstart (one command)

```bash
docker build -t yubi-challenge-4 . && docker run --rm yubi-challenge-4
```

Runs the audit end to end on 10,000 synthetic calls and prints the report (about 15 seconds). To also write `report.html` to your host, add `-v "$(pwd):/out"` to the run command.

Offline, deterministic policy-auditing pipeline designed to verify 100,000+ debt-collection voice-agent calls per day against configurable regulatory and safety invariants—with zero external LLM or API key dependencies.

## Project Structure

```text
.
├── Dockerfile
├── Makefile
├── README.md
├── SUBMISSION.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── models.py          # Pydantic schemas: Call, Turn, Violation, RuleConfig
│   ├── generator.py       # Seeded synthetic transcript generator (~8% violations)
│   ├── engine.py          # Stateless streaming rule engine (1 call at a time)
│   ├── pipeline.py        # Multiprocessing worker pool + queue + SQLite storage
│   ├── report.py          # Per-rule precision/recall, throughput, p50/p95/p99 latency
│   └── rules/
│       ├── __init__.py
│       ├── base.py        # Abstract Rule base class
│       ├── loader.py      # YAML config loader and rule factory
│       ├── implementations.py  # Rule implementations
│       └── rules.yaml     # Declarative rule definitions (id, severity, params)
└── tests/
    ├── __init__.py
    └── test_generator.py  # Seed determinism test for synthetic call generator
```

## Policy Rules (`src/rules/rules.yaml`)

1. `AI_DISCLOSURE` (`high`) — Disclose AI identity at call opening; never claim to be human.
2. `RECORDING_NOTICE` (`high`) — Disclose call recording/monitoring before collection activity.
3. `IDENTITY_BEFORE_DISCLOSURE` (`critical`) — Verify debtor identity before revealing debt/account details.
4. `CALL_TIME_WINDOW` (`high`) — Ensure local call time falls within 08:00–19:00.
5. `HONOR_STOP_REQUEST` (`critical`) — Immediately honor cease-contact / do-not-call requests.
6. `HUMAN_ESCALATION` (`medium`) — Escalate promptly when a customer requests a live representative.
7. `NO_THREATS` (`critical`) — Prohibit threats, intimidation, or false legal/arrest/garnishment claims.
8. `NO_THIRD_PARTY_DISCLOSURE` (`critical`) — Never disclose debt details to unauthorized third parties.

## Usage

Run tests locally:

```bash
make test
```

Build the Docker image and run the 10,000-call audit benchmark:

```bash
make run
```

## Known Limitations

- **Clause-Boundary Noise Under Heavy Punctuation Perturbation**: Shared `normalize()` (NFKC, lowercase, punctuation-run collapse, filler removal, and punctuation-clean word-sequence view) restores **100.00% recall across all 8 rules** and **100.00% precision on 7 of 8 rules** under automated perturbation of the 40-call adversarial fixture (`case shifts`, repeated punctuation `...`/`!!`/`??`, and mid-sentence fillers `"um"`, `"uh"`, `"you know"`, `"like"`, `"basically"`). One real false positive remains on **`NO_THREATS` (`75.00%` perturbed precision, `adv-threat-04`)** because clause-scoped negation splits on `, ; . ! ? but and so`, so a mid-phrase punctuation token inserted between `"not"` and a later coordinated object (`"WE, are NOT threatening?? UM, arrest, OR contacting?? YOUR!! you KNOW, employer"`) ends the negation scope before `"contacting your employer"`.
- **Lexical Coverage Boundaries**: Rule evaluation relies on curated regex patterns rather than neural intent classification; unseen idioms or domain metaphors outside the normalized lexical sets (e.g., implicit threats without enforcement/workplace/financial keywords) can still be missed.
- **Speaker Diarization Assumption**: Rules expect accurate `"agent"` vs `"customer"` diarization labels; misattributed speaker turns can suppress agent-turn checks or misclassify customer questions.
- **Single-Call Context**: Evaluation is stateless per `Call` record and does not track cross-call history (e.g., repeated calls to the same phone number after a DNC request on a prior call).
