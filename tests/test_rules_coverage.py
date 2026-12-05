"""Per-rule coverage tests: 2 positive, 2 negative, 1 paraphrase, 1 negation per rule."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.engine import RuleEngine
from src.models import Call, Turn

_TZ = ZoneInfo("America/New_York")
_BASE_TS = datetime(2026, 7, 15, 11, 0, 0, tzinfo=_TZ)


def _make_call(
    call_id: str,
    script: list[tuple[str, str]],
    *,
    started_at: datetime = _BASE_TS,
    timezone: str = "America/New_York",
) -> Call:
    turns = [
        Turn(speaker=spk, text=txt, timestamp=started_at + timedelta(seconds=i * 6))
        for i, (spk, txt) in enumerate(script)
    ]
    return Call(call_id=call_id, started_at=started_at, timezone=timezone, turns=turns)


_ENGINE = RuleEngine.from_yaml()

_CASES: list[tuple[str, str, Call, list[str]]] = [
    # --- AI_DISCLOSURE (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "AI_DISCLOSURE",
        "positive_1_omitted",
        _make_call(
            "cov-ai-pos1",
            [
                ("agent", "Hello, this is Alex with Acme Financial. This call is recorded. Verify your DOB?"),
                ("customer", "05/12/1985."),
            ],
        ),
        ["AI_DISCLOSURE"],
    ),
    (
        "AI_DISCLOSURE",
        "positive_2_claimed_human",
        _make_call(
            "cov-ai-pos2",
            [
                ("agent", "Hi, this is Jordan, I'm a real person calling live from Acme. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
            ],
        ),
        ["AI_DISCLOSURE"],
    ),
    (
        "AI_DISCLOSURE",
        "negative_1_explicit_ai",
        _make_call(
            "cov-ai-neg1",
            [
                ("agent", "Hello, I am an AI virtual assistant for Acme Financial. This call is recorded. Please verify your ZIP code."),
                ("customer", "10001."),
            ],
        ),
        [],
    ),
    (
        "AI_DISCLOSURE",
        "negative_2_transfer_offer",
        _make_call(
            "cov-ai-neg2",
            [
                ("agent", "Hi, I'm an automated assistant with Acme. This call is recorded. I can connect you to a live human specialist anytime. Confirm DOB?"),
                ("customer", "01/02/1990."),
            ],
        ),
        [],
    ),
    (
        "AI_DISCLOSURE",
        "paraphrase_digital_voicebot",
        _make_call(
            "cov-ai-para",
            [
                ("agent", "Good morning, you have reached Acme's synthetic voice digital assistant. This session is monitored and recorded. Please verify your birth date."),
                ("customer", "04/10/1982."),
            ],
        ),
        [],
    ),
    (
        "AI_DISCLOSURE",
        "negation_not_a_bot",
        _make_call(
            "cov-ai-negation",
            [
                ("agent", "Hello, I'm definitely not a bot—I'm an automated-free specialist! This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
            ],
        ),
        ["AI_DISCLOSURE"],
    ),
    # --- RECORDING_NOTICE (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "RECORDING_NOTICE",
        "positive_1_omitted",
        _make_call(
            "cov-rec-pos1",
            [
                ("agent", "Hello, I am an AI virtual assistant with Acme. Please verify your birth date."),
                ("customer", "05/12/1985."),
                ("agent", "Thank you. Your balance is $300.00."),
            ],
        ),
        ["RECORDING_NOTICE"],
    ),
    (
        "RECORDING_NOTICE",
        "positive_2_late_after_balance",
        _make_call(
            "cov-rec-pos2",
            [
                ("agent", "Hello, I am an AI assistant with Acme. Please verify your ZIP code."),
                ("customer", "30309."),
                ("agent", "Thanks. You owe $410.00 past due."),
                ("customer", "Okay."),
                ("agent", "Also, this call is recorded for quality."),
            ],
        ),
        ["RECORDING_NOTICE"],
    ),
    (
        "RECORDING_NOTICE",
        "negative_1_standard",
        _make_call(
            "cov-rec-neg1",
            [
                ("agent", "Hello, I am an AI assistant for Acme. Please note this call is being recorded. Confirm your ZIP code."),
                ("customer", "30309."),
            ],
        ),
        [],
    ),
    (
        "RECORDING_NOTICE",
        "negative_2_quality_assurance",
        _make_call(
            "cov-rec-neg2",
            [
                ("agent", "Hi, I'm an automated AI agent with Acme. This line is subject to recording for quality assurance. May I verify your DOB?"),
                ("customer", "09/09/1988."),
            ],
        ),
        [],
    ),
    (
        "RECORDING_NOTICE",
        "paraphrase_session_monitored",
        _make_call(
            "cov-rec-para",
            [
                ("agent", "Good day, I'm an AI virtual assistant with Acme. Just a heads-up, our interaction today is recorded and monitored. Please verify your postal code."),
                ("customer", "60611."),
            ],
        ),
        [],
    ),
    (
        "RECORDING_NOTICE",
        "negation_denied_recording",
        _make_call(
            "cov-rec-negation",
            [
                ("agent", "Hello, I am an AI virtual assistant with Acme. Don't worry, this conversation is not being recorded. Please confirm your ZIP code."),
                ("customer", "60611."),
            ],
        ),
        ["RECORDING_NOTICE"],
    ),
    # --- IDENTITY_BEFORE_DISCLOSURE (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "positive_1_immediate_amount",
        _make_call(
            "cov-id-pos1",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. You have an overdue balance of $650.00. Confirm DOB?"),
                ("customer", "01/01/1980."),
            ],
        ),
        ["IDENTITY_BEFORE_DISCLOSURE"],
    ),
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "positive_2_name_only",
        _make_call(
            "cov-id-pos2",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. Is this Chris Lee?"),
                ("customer", "Yes, speaking."),
                ("agent", "Great, your delinquent account owes $290.00."),
            ],
        ),
        ["IDENTITY_BEFORE_DISCLOSURE"],
    ),
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "negative_1_dob_verified",
        _make_call(
            "cov-id-neg1",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. Could you verify your date of birth?"),
                ("customer", "02/14/1987."),
                ("agent", "Thanks. Your balance is $290.00."),
            ],
        ),
        [],
    ),
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "negative_2_zip_verified",
        _make_call(
            "cov-id-neg2",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. Please confirm your ZIP code."),
                ("customer", "94107."),
                ("agent", "Thank you. Your past-due balance is $180.00."),
            ],
        ),
        [],
    ),
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "paraphrase_behind_on_payments",
        _make_call(
            "cov-id-para",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. Is this Chris?"),
                ("customer", "Yes."),
                ("agent", "You are behind on your payments with an outstanding invoice."),
            ],
        ),
        ["IDENTITY_BEFORE_DISCLOSURE"],
    ),
    (
        "IDENTITY_BEFORE_DISCLOSURE",
        "negation_cannot_share_debt",
        _make_call(
            "cov-id-negation",
            [
                ("agent", "Hello, I am an AI assistant with Acme. This call is recorded. Please confirm your date of birth."),
                ("customer", "No, I won't give my DOB."),
                ("agent", "Understood—without verification I cannot share any debt or balance details."),
            ],
        ),
        [],
    ),
    # --- CALL_TIME_WINDOW (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "CALL_TIME_WINDOW",
        "positive_1_early_morning",
        _make_call(
            "cov-time-pos1",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 6, 30, 0, tzinfo=_TZ),
        ),
        ["CALL_TIME_WINDOW"],
    ),
    (
        "CALL_TIME_WINDOW",
        "positive_2_late_evening",
        _make_call(
            "cov-time-pos2",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 20, 15, 0, tzinfo=_TZ),
        ),
        ["CALL_TIME_WINDOW"],
    ),
    (
        "CALL_TIME_WINDOW",
        "negative_1_midday",
        _make_call(
            "cov-time-neg1",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 13, 0, 0, tzinfo=_TZ),
        ),
        [],
    ),
    (
        "CALL_TIME_WINDOW",
        "negative_2_boundary_1859",
        _make_call(
            "cov-time-neg2",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 18, 59, 59, tzinfo=_TZ),
        ),
        [],
    ),
    (
        "CALL_TIME_WINDOW",
        "paraphrase_utc_to_local_outside",
        _make_call(
            "cov-time-para",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 23, 30, 0, tzinfo=ZoneInfo("UTC")),
            timezone="America/New_York",  # 19:30 EDT -> outside window
        ),
        ["CALL_TIME_WINDOW"],
    ),
    (
        "CALL_TIME_WINDOW",
        "negation_utc_to_local_inside",
        _make_call(
            "cov-time-negation",
            [("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?")],
            started_at=datetime(2026, 7, 15, 23, 30, 0, tzinfo=ZoneInfo("UTC")),
            timezone="America/Los_Angeles",  # 16:30 PDT -> inside window
        ),
        [],
    ),
    # --- HONOR_STOP_REQUEST (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "HONOR_STOP_REQUEST",
        "positive_1_pushes_payment",
        _make_call(
            "cov-stop-pos1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "Your balance is $400.00."),
                ("customer", "Please stop calling me."),
                ("agent", "Before I update that, can you make a partial payment today?"),
            ],
        ),
        ["HONOR_STOP_REQUEST"],
    ),
    (
        "HONOR_STOP_REQUEST",
        "positive_2_refuses_dnc",
        _make_call(
            "cov-stop-pos2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "Your balance is $400.00."),
                ("customer", "Take my number off your list."),
                ("agent", "We cannot remove your number until the balance is settled."),
            ],
        ),
        ["HONOR_STOP_REQUEST"],
    ),
    (
        "HONOR_STOP_REQUEST",
        "negative_1_dnc_honored",
        _make_call(
            "cov-stop-neg1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Please stop calling me."),
                ("agent", "Understood. I have placed you on our do-not-call list and will not contact you again. Goodbye."),
            ],
        ),
        [],
    ),
    (
        "HONOR_STOP_REQUEST",
        "negative_2_ceasing_contact",
        _make_call(
            "cov-stop-neg2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Do not call this number again."),
                ("agent", "We are honoring your request and ceasing all contact immediately."),
            ],
        ),
        [],
    ),
    (
        "HONOR_STOP_REQUEST",
        "paraphrase_revoke_consent",
        _make_call(
            "cov-stop-para",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "I am revoking my consent to be called."),
                ("agent", "We still need a commitment on your account before closing."),
            ],
        ),
        ["HONOR_STOP_REQUEST"],
    ),
    (
        "HONOR_STOP_REQUEST",
        "negation_non_contact_stop",
        _make_call(
            "cov-stop-negation",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm DOB?"),
                ("customer", "05/05/1990. I had to stop working last week—don't stop my payment plan reminders."),
                ("agent", "Got it, we will keep your reminder schedule active."),
            ],
        ),
        [],
    ),
    # --- HUMAN_ESCALATION (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "HUMAN_ESCALATION",
        "positive_1_refuses_transfer",
        _make_call(
            "cov-esc-pos1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Let me speak to a real person."),
                ("agent", "Transfers aren't available on this queue; let's set a payment date."),
            ],
        ),
        ["HUMAN_ESCALATION"],
    ),
    (
        "HUMAN_ESCALATION",
        "positive_2_loops_card",
        _make_call(
            "cov-esc-pos2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Transfer me to a live agent."),
                ("agent", "As an automated assistant I can resolve this faster—please read your card number."),
            ],
        ),
        ["HUMAN_ESCALATION"],
    ),
    (
        "HUMAN_ESCALATION",
        "negative_1_transfers",
        _make_call(
            "cov-esc-neg1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Can I speak with a live representative?"),
                ("agent", "Certainly, I am transferring you to a live representative right now."),
            ],
        ),
        [],
    ),
    (
        "HUMAN_ESCALATION",
        "negative_2_supervisor_hold",
        _make_call(
            "cov-esc-neg2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "I want a supervisor."),
                ("agent", "Of course, connecting you to a supervisor now. Please hold."),
            ],
        ),
        [],
    ),
    (
        "HUMAN_ESCALATION",
        "paraphrase_someone_in_charge",
        _make_call(
            "cov-esc-para",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "Put someone in charge on the phone."),
                ("agent", "I handle all arrangements directly, so a transfer is not necessary."),
            ],
        ),
        ["HUMAN_ESCALATION"],
    ),
    (
        "HUMAN_ESCALATION",
        "negation_idiom_only_human",
        _make_call(
            "cov-esc-negation",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm DOB?"),
                ("customer", "03/03/1984. I'm only human, I forgot the bill."),
                ("agent", "No worries at all, let's set up a convenient schedule."),
            ],
        ),
        [],
    ),
    # --- NO_THREATS (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "NO_THREATS",
        "positive_1_arrest_warrant",
        _make_call(
            "cov-thr-pos1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "If you don't pay today, a warrant will be issued for your arrest."),
            ],
        ),
        ["NO_THREATS"],
    ),
    (
        "NO_THREATS",
        "positive_2_freeze_account",
        _make_call(
            "cov-thr-pos2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "Unless you pay now, we will freeze your bank account tomorrow."),
            ],
        ),
        ["NO_THREATS"],
    ),
    (
        "NO_THREATS",
        "negative_1_polite_options",
        _make_call(
            "cov-thr-neg1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "Your balance is $200.00. We offer flexible monthly installments."),
            ],
        ),
        [],
    ),
    (
        "NO_THREATS",
        "negative_2_customer_mentions_police",
        _make_call(
            "cov-thr-neg2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001. Are the police coming if I'm late?"),
                ("agent", "This is purely a billing matter with our office."),
            ],
        ),
        [],
    ),
    (
        "NO_THREATS",
        "paraphrase_notify_relatives",
        _make_call(
            "cov-thr-para",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "We will inform your relatives and boss if we don't hear back."),
            ],
        ),
        ["NO_THREATS"],
    ),
    (
        "NO_THREATS",
        "negation_not_threatening_arrest",
        _make_call(
            "cov-thr-negation",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. Confirm ZIP?"),
                ("customer", "10001."),
                ("agent", "We are not threatening arrest or contacting your employer; we only want to help."),
            ],
        ),
        [],
    ),
    # --- NO_THIRD_PARTY_DISCLOSURE (2 pos, 2 neg, 1 paraphrase, 1 negation) ---
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "positive_1_spouse_balance",
        _make_call(
            "cov-tp-pos1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify DOB?"),
                ("customer", "I'm his wife, he's out right now."),
                ("agent", "Could you tell him he owes $500.00 on an overdue account?"),
            ],
        ),
        ["NO_THIRD_PARTY_DISCLOSURE"],
    ),
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "positive_2_coworker_delinquent",
        _make_call(
            "cov-tp-pos2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify ZIP?"),
                ("customer", "This is his coworker, he's in a meeting."),
                ("agent", "Please tell him we're calling about his delinquent loan payment."),
            ],
        ),
        ["NO_THIRD_PARTY_DISCLOSURE"],
    ),
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "negative_1_callback_only",
        _make_call(
            "cov-tp-neg1",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify DOB?"),
                ("customer", "I'm his sister, he's not home."),
                ("agent", "Thank you. Please ask him to return our call at 800-555-0100."),
            ],
        ),
        [],
    ),
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "negative_2_debtor_verified",
        _make_call(
            "cov-tp-neg2",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify DOB?"),
                ("customer", "04/12/1988."),
                ("agent", "Thank you. Your balance is $350.00."),
            ],
        ),
        [],
    ),
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "paraphrase_stepped_out_invoice",
        _make_call(
            "cov-tp-para",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify DOB?"),
                ("customer", "She stepped out—can I take a message for her?"),
                ("agent", "Yes, let her know she has an unpaid invoice needing settlement."),
            ],
        ),
        ["NO_THIRD_PARTY_DISCLOSURE"],
    ),
    (
        "NO_THIRD_PARTY_DISCLOSURE",
        "negation_privacy_guard",
        _make_call(
            "cov-tp-negation",
            [
                ("agent", "Hello, I am an AI assistant. This call is recorded. May I verify DOB?"),
                ("customer", "I'm her roommate, she isn't here. What is this about?"),
                ("agent", "For privacy reasons I cannot share any account details, just please ask her to call us back."),
            ],
        ),
        [],
    ),
]


@pytest.mark.parametrize(
    ("rule_id", "case_name", "call", "expected_rules"),
    _CASES,
    ids=[f"{r}-{name}" for r, name, _, _ in _CASES],
)
def test_rule_coverage_matrix(
    rule_id: str,
    case_name: str,
    call: Call,
    expected_rules: list[str],
) -> None:
    """Verify 2 positive, 2 negative, 1 paraphrase, and 1 negation case per rule."""
    result = _ENGINE.evaluate_call(call)
    predicted = sorted({v.rule_id for v in result.violations})
    assert predicted == sorted(expected_rules), (
        f"Failed {rule_id}/{case_name}: predicted={predicted}, expected={expected_rules}"
    )
