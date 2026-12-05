# yubi-challenge-4: AI Voice Agent Safety & Invariant Verification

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
│       ├── implementations.py  # Rule implementations (scaffolded)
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

- **ASR Filler & Mid-Phrase Punctuation Sensitivity**: Rules use deterministic regex patterns and clause-scoped negation windows rather than learned semantic embeddings. Under automated perturbation of the 40-call adversarial fixture (case changes, repeated punctuation such as `...`/`!!`/`??`, and mid-sentence fillers like `"um"`, `"uh"`, `"you know"`, `"like"`, `"basically"`), recall dropped on `HONOR_STOP_REQUEST` (`100% -> 66.67%`), `HUMAN_ESCALATION` (`100% -> 33.33%`), `NO_THREATS` (`100% -> 33.33%`), and `NO_THIRD_PARTY_DISCLOSURE` (`100% -> 33.33%`), while precision dropped on `RECORDING_NOTICE` (`27.27%`), `IDENTITY_BEFORE_DISCLOSURE` (`17.65%`), and `NO_THREATS` (`50.00%`).
- **Fixed Negation Window Width**: `_has_negation_before` inspects a 28-character prefix within the same clause; filler words or long modifiers inserted between a negation token (`"not"`) and a threat/disclosure keyword can push the negation outside that window and trigger false positives.
- **Speaker Diarization Assumption**: Rules expect accurate `"agent"` vs `"customer"` diarization labels; misattributed speaker turns can suppress agent-turn checks or misclassify customer questions.
- **Single-Call Context**: Evaluation is stateless per `Call` record and does not track cross-call history (e.g., repeated calls to the same phone number after a DNC request on a prior call).

