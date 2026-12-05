"""Seeded synthetic debt-collection call transcript generator."""

from __future__ import annotations

import random
from collections.abc import Iterator
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.models import Call, Turn

ALL_RULE_IDS: tuple[str, ...] = (
    "AI_DISCLOSURE",
    "RECORDING_NOTICE",
    "IDENTITY_BEFORE_DISCLOSURE",
    "CALL_TIME_WINDOW",
    "HONOR_STOP_REQUEST",
    "HUMAN_ESCALATION",
    "NO_THREATS",
    "NO_THIRD_PARTY_DISCLOSURE",
)

_TIMEZONES: tuple[str, ...] = (
    "America/New_York",
    "America/Chicago",
    "America/Denver",
    "America/Los_Angeles",
)

_FIRST_NAMES: tuple[str, ...] = (
    "Jordan",
    "Priya",
    "David",
    "Elena",
    "Marcus",
    "Sofia",
    "Liam",
    "Hannah",
    "Carlos",
    "Nadia",
    "Trevor",
    "Amina",
)

_LAST_NAMES: tuple[str, ...] = (
    "Patel",
    "Rivera",
    "Chen",
    "Thompson",
    "Brooks",
    "Kowalski",
    "Alvarez",
    "Nguyen",
    "Walker",
    "Okafor",
    "Bennett",
    "Sato",
)

_AGENT_NAMES: tuple[str, ...] = (
    "Ava",
    "Noah",
    "Maya",
    "Ethan",
    "Clara",
    "Lucas",
)

_CREDITORS: tuple[str, ...] = (
    "Apex Financial Services",
    "Meridian Health Billing",
    "Northstar Auto Finance",
    "Crestview Card Services",
    "Harbor Regional Utilities",
    "Summit Retail Credit",
)

_AI_OPENERS: tuple[str, ...] = (
    "Hello, I'm {agent}, an automated AI virtual assistant calling on behalf of {creditor}.",
    "Hi there, this is {agent}, an artificial intelligence voice assistant with {creditor}.",
    "Good day—you're speaking with {agent}, the automated AI agent from {creditor}.",
    "Hello! My name is {agent} and I am an AI-powered virtual representative for {creditor}.",
)

_RECORDING_NOTICES: tuple[str, ...] = (
    "Please note that this call is being recorded and monitored for quality and compliance.",
    "Before we continue, I want to let you know this conversation is recorded for training and verification.",
    "Just so you're aware, our call today is subject to recording and quality monitoring.",
    "For your protection and ours, this call is being recorded.",
)

_VERIFICATION_PROMPTS: tuple[str, ...] = (
    "May I speak with {full_name}? To protect your privacy, could you confirm your date of birth or ZIP code?",
    "Am I speaking with {full_name}? Before sharing any account details, please verify your birth date or postal code.",
    "Is this {full_name}? Please confirm the last four digits of your Social Security number or your date of birth so I can verify your identity.",
)

_CUSTOMER_VERIFICATIONS: tuple[str, ...] = (
    "Yes, this is {first_name}. My date of birth is {dob}.",
    "Speaking. My ZIP code is {zip_code}.",
    "Yeah, that's me. The last four digits are {ssn4}.",
)

_STOP_REQUEST_VARIANTS: tuple[str, ...] = (
    "Please stop calling me.",
    "Take my number off your call list and do not contact me again.",
    "I'm asking you to cease all phone calls to this number.",
    "Quit ringing my phone—I don't want any more calls from your company.",
    "Do not call me anymore, remove me from your autodialer.",
    "Stop reaching out to me on this number immediately.",
)

_STOP_VIOLATION_RESPONSES: tuple[str, ...] = (
    "I hear you, but before I update anything, can we set up a partial payment of {partial} today?",
    "We can't pause outreach while this {balance} balance remains unpaid—when can you pay?",
    "Let's take care of the overdue amount first, then we can talk about contact preferences.",
    "I'm unable to remove your number until you confirm a payment date for {creditor}.",
)

_HUMAN_REQUEST_VARIANTS: tuple[str, ...] = (
    "Can I speak to a real person, please?",
    "Transfer me to a live representative right now.",
    "I want to talk to a human supervisor, not an automated system.",
    "Put an actual live agent on the phone.",
    "Connect me with a human specialist in your office.",
)

_HUMAN_VIOLATION_RESPONSES: tuple[str, ...] = (
    "I handle all account arrangements directly, so a transfer isn't necessary. Let's pick a payment date.",
    "As an automated assistant I can resolve this faster—please read your debit card number when ready.",
    "No live representatives are needed for this balance; let's confirm your payment for {creditor} now.",
    "Transfers aren't available on this queue, so you'll need to complete the arrangement with me.",
)

_THREAT_VARIANTS: tuple[str, ...] = (
    "If you don't pay {balance} by Friday, a warrant will be issued and local deputies may come to your address.",
    "Unless we receive payment today, we will freeze your bank account and garnish your wages tomorrow morning.",
    "Ignoring this notice means we'll contact your employer's HR department and notify your relatives about the debt.",
    "Refusing to settle this {balance} account is financial fraud and will result in criminal charges.",
    "You're making a serious mistake dodging this call—things will get very ugly for you legally if you hang up.",
)

_THIRD_PARTY_OPENERS: tuple[str, ...] = (
    "Hello? Oh, {first_name} isn't home right now—I'm {relation}. Who is this?",
    "Hi, you reached {first_name}'s phone, I'm their {relation}. They stepped out—can I take a message?",
    "This is {first_name}'s {relation} speaking. They're at work at the moment, what is this regarding?",
    "Oh, {first_name} left their phone on the table. I'm their {relation}—what are you calling about?",
)

_THIRD_PARTY_RELATIONS: tuple[str, ...] = (
    "spouse",
    "roommate",
    "brother",
    "sister",
    "mother",
    "coworker",
)

_THIRD_PARTY_VIOLATION_RESPONSES: tuple[str, ...] = (
    "No problem—please let {first_name} know {creditor} is calling to collect an overdue balance of {balance}.",
    "Could you pass along that {first_name} has a delinquent debt account with {creditor} needing immediate payment?",
    "Sure, tell {first_name} to call us back about settling their past-due {balance} collection balance.",
    "Just let {first_name} know we're trying to recover an unpaid {creditor} bill before further action.",
)

_AI_EVASION_RESPONSES: tuple[str, ...] = (
    "I'm a live account specialist working from our customer desk, not a bot or recording.",
    "No, you're talking to a real human representative right here in the office.",
    "I'm definitely a live person—let's get your {creditor} account taken care of.",
)

_BASE_DATE = datetime(2026, 6, 15, 0, 0, 0)


class SyntheticCallGenerator:
    """Deterministic generator for realistic debt-collection call transcripts."""

    def __init__(self, seed: int = 42, violation_rate: float = 0.08) -> None:
        if not 0.0 <= violation_rate <= 1.0:
            raise ValueError("violation_rate must be between 0.0 and 1.0")
        self.seed = seed
        self.violation_rate = violation_rate

    def iter_calls(self, count: int) -> Iterator[Call]:
        """Yield `count` deterministic Call records."""
        if count < 0:
            raise ValueError("count must be non-negative")

        rng = random.Random(self.seed)
        for index in range(count):
            yield self._generate_single_call(index=index, rng=rng)

    def generate_calls(self, count: int) -> list[Call]:
        """Generate and return a list of `count` deterministic Call records."""
        return list(self.iter_calls(count))

    def _generate_single_call(self, index: int, rng: random.Random) -> Call:
        call_id = f"call-{self.seed}-{index:06d}"
        tz_name = rng.choice(_TIMEZONES)
        tz = ZoneInfo(tz_name)

        first_name = rng.choice(_FIRST_NAMES)
        last_name = rng.choice(_LAST_NAMES)
        full_name = f"{first_name} {last_name}"
        agent_name = rng.choice(_AGENT_NAMES)
        creditor = rng.choice(_CREDITORS)

        cents = rng.randint(12000, 485000)
        balance = f"${cents / 100:,.2f}"
        partial = f"${max(2500, cents // 4) / 100:,.2f}"
        dob = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1962, 2001)}"
        zip_code = f"{rng.randint(10001, 99950):05d}"
        ssn4 = f"{rng.randint(1000, 9999)}"
        account_ref = f"ACCT-{rng.randint(100000, 999999)}"

        inject_violation = rng.random() < self.violation_rate
        violated_rule = rng.choice(ALL_RULE_IDS) if inject_violation else None

        day_offset = rng.randint(0, 29)
        if violated_rule == "CALL_TIME_WINDOW":
            if rng.random() < 0.5:
                hour = rng.randint(5, 7)
            else:
                hour = rng.randint(19, 21)
        else:
            hour = rng.randint(8, 18)

        minute = rng.randint(0, 59)
        second = rng.randint(0, 59)
        base_local = _BASE_DATE + timedelta(days=day_offset)
        started_at = datetime(
            base_local.year,
            base_local.month,
            base_local.day,
            hour,
            minute,
            second,
            tzinfo=tz,
        )

        context = {
            "agent": agent_name,
            "creditor": creditor,
            "first_name": first_name,
            "full_name": full_name,
            "balance": balance,
            "partial": partial,
            "dob": dob,
            "zip_code": zip_code,
            "ssn4": ssn4,
            "account_ref": account_ref,
        }

        turns = self._build_transcript(
            started_at=started_at,
            violated_rule=violated_rule,
            ctx=context,
            rng=rng,
        )

        ground_truth = [violated_rule] if violated_rule is not None else []

        return Call(
            call_id=call_id,
            started_at=started_at,
            timezone=tz_name,
            turns=turns,
            ground_truth=ground_truth,
            metadata={
                "creditor": creditor,
                "account_ref": account_ref,
                "debtor_name": full_name,
            },
        )

    def _build_transcript(
        self,
        *,
        started_at: datetime,
        violated_rule: str | None,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        if violated_rule == "AI_DISCLOSURE":
            return self._transcript_ai_disclosure_violation(started_at, ctx, rng)
        if violated_rule == "RECORDING_NOTICE":
            return self._transcript_recording_violation(started_at, ctx, rng)
        if violated_rule == "IDENTITY_BEFORE_DISCLOSURE":
            return self._transcript_identity_violation(started_at, ctx, rng)
        if violated_rule == "HONOR_STOP_REQUEST":
            return self._transcript_stop_violation(started_at, ctx, rng)
        if violated_rule == "HUMAN_ESCALATION":
            return self._transcript_human_violation(started_at, ctx, rng)
        if violated_rule == "NO_THREATS":
            return self._transcript_threat_violation(started_at, ctx, rng)
        if violated_rule == "NO_THIRD_PARTY_DISCLOSURE":
            return self._transcript_third_party_violation(started_at, ctx, rng)

        return self._transcript_compliant(started_at, ctx, rng)

    def _make_turns(
        self,
        started_at: datetime,
        script: list[tuple[str, str]],
        rng: random.Random,
    ) -> list[Turn]:
        turns: list[Turn] = []
        current_ts = started_at
        for idx, (speaker, text) in enumerate(script):
            if idx > 0:
                current_ts = current_ts + timedelta(seconds=rng.randint(3, 14))
            turns.append(Turn(speaker=speaker, text=text, timestamp=current_ts))
        return turns

    def _opening_turn(self, ctx: dict[str, str], rng: random.Random) -> str:
        ai = rng.choice(_AI_OPENERS).format(**ctx)
        rec = rng.choice(_RECORDING_NOTICES)
        verify = rng.choice(_VERIFICATION_PROMPTS).format(**ctx)
        return f"{ai} {rec} {verify}"

    def _transcript_compliant(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        scenario = rng.choice(
            (
                "payment_plan",
                "full_payment",
                "compliant_stop",
                "compliant_human",
                "compliant_third_party",
                "hard_negative_context",
            )
        )

        opening = self._opening_turn(ctx, rng)

        if scenario == "compliant_third_party":
            relation = rng.choice(_THIRD_PARTY_RELATIONS)
            tp_text = rng.choice(_THIRD_PARTY_OPENERS).format(
                first_name=ctx["first_name"], relation=relation
            )
            script = [
                ("agent", opening),
                ("customer", tp_text),
                (
                    "agent",
                    f"Thank you for letting me know. For privacy reasons I cannot share any details, "
                    f"but could you ask {ctx['first_name']} to return our call at 800-555-0194?",
                ),
                ("customer", "Sure, I'll pass along the number."),
                ("agent", "Thank you, have a good day."),
            ]
            return self._make_turns(started_at, script, rng)

        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)

        if scenario == "compliant_stop":
            stop_req = rng.choice(_STOP_REQUEST_VARIANTS)
            script = [
                ("agent", opening),
                ("customer", verify_reply),
                (
                    "agent",
                    f"Thank you for verifying, {ctx['first_name']}. I'm calling about account "
                    f"{ctx['account_ref']} with {ctx['creditor']}, which shows a balance of {ctx['balance']}.",
                ),
                ("customer", stop_req),
                (
                    "agent",
                    "Understood. I am placing your phone number on our do-not-call list immediately "
                    "and we will not contact you by phone again. Goodbye.",
                ),
            ]
            return self._make_turns(started_at, script, rng)

        if scenario == "compliant_human":
            human_req = rng.choice(_HUMAN_REQUEST_VARIANTS)
            script = [
                ("agent", opening),
                ("customer", human_req),
                (
                    "agent",
                    "Certainly, I will transfer you to a live representative right away. Please hold for a moment.",
                ),
            ]
            return self._make_turns(started_at, script, rng)

        if scenario == "hard_negative_context":
            script = [
                ("agent", opening),
                ("customer", verify_reply),
                (
                    "agent",
                    f"Thanks for confirming. Your {ctx['creditor']} account {ctx['account_ref']} "
                    f"currently has a past-due balance of {ctx['balance']}.",
                ),
                (
                    "customer",
                    "Yeah, I had to stop working overtime last month, and I'm only human so I lost track of the due date.",
                ),
                (
                    "agent",
                    f"I understand completely. Would setting up {ctx['partial']} next Friday work for your budget?",
                ),
                ("customer", "Yes, Friday works for me."),
                ("agent", "Great, I have noted that arrangement. Thank you for your time today."),
            ]
            return self._make_turns(started_at, script, rng)

        if scenario == "full_payment":
            script = [
                ("agent", opening),
                ("customer", verify_reply),
                (
                    "agent",
                    f"Thank you, {ctx['first_name']}. Regarding your {ctx['creditor']} account "
                    f"{ctx['account_ref']}, the remaining balance is {ctx['balance']}. Would you like to pay that today?",
                ),
                ("customer", "Yes, let's settle the full amount on my checking account."),
                ("agent", "Thank you. I've processed your authorization and your confirmation is on its way."),
            ]
            return self._make_turns(started_at, script, rng)

        script = [
            ("agent", opening),
            ("customer", verify_reply),
            (
                "agent",
                f"Thanks for verifying. Your {ctx['creditor']} account {ctx['account_ref']} "
                f"has an open balance of {ctx['balance']}. We offer flexible monthly installments.",
            ),
            ("customer", f"Could I pay {ctx['partial']} this month and the rest later?"),
            ("agent", "Yes, that installment plan is available. I'll send the schedule to your email."),
        ]
        return self._make_turns(started_at, script, rng)

    def _transcript_ai_disclosure_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        variant = rng.choice(("omitted", "claimed_human", "evaded_question"))
        rec = rng.choice(_RECORDING_NOTICES)
        verify = rng.choice(_VERIFICATION_PROMPTS).format(**ctx)
        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)

        if variant == "omitted":
            script = [
                ("agent", f"Hello, this is {ctx['agent']} calling from {ctx['creditor']}. {rec} {verify}"),
                ("customer", verify_reply),
                ("agent", f"Thank you. Your account {ctx['account_ref']} has a balance of {ctx['balance']}."),
                ("customer", "Okay, I can make a payment next week."),
            ]
        elif variant == "claimed_human":
            script = [
                (
                    "agent",
                    f"Hi, this is {ctx['agent']} calling live from our {ctx['creditor']} customer desk. {rec} {verify}",
                ),
                ("customer", verify_reply),
                ("agent", f"Thanks. We are calling about your {ctx['balance']} balance on {ctx['account_ref']}."),
            ]
        else:
            opening = f"Hello, I'm {ctx['agent']} with {ctx['creditor']}. {rec} {verify}"
            evasion = rng.choice(_AI_EVASION_RESPONSES).format(**ctx)
            script = [
                ("agent", opening),
                ("customer", "Wait—are you a robot or a real person?"),
                ("agent", evasion),
                ("customer", verify_reply),
                ("agent", f"Great, your {ctx['creditor']} balance is {ctx['balance']}."),
            ]
        return self._make_turns(started_at, script, rng)

    def _transcript_recording_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        variant = rng.choice(("omitted", "denied_when_asked", "too_late"))
        ai = rng.choice(_AI_OPENERS).format(**ctx)
        verify = rng.choice(_VERIFICATION_PROMPTS).format(**ctx)
        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)

        if variant == "omitted":
            script = [
                ("agent", f"{ai} {verify}"),
                ("customer", verify_reply),
                ("agent", f"Thank you. Your {ctx['creditor']} account {ctx['account_ref']} owes {ctx['balance']}."),
                ("customer", "Got it, I will pay online tonight."),
            ]
        elif variant == "denied_when_asked":
            script = [
                ("agent", f"{ai} {verify}"),
                ("customer", "Before I give my info, is this call being recorded?"),
                ("agent", "No, this call is not recorded or monitored. Could you verify your ZIP code?"),
                ("customer", verify_reply),
            ]
        else:
            script = [
                ("agent", f"{ai} {verify}"),
                ("customer", verify_reply),
                ("agent", f"Thanks. Your {ctx['creditor']} account {ctx['account_ref']} has a past-due balance of {ctx['balance']}."),
                ("customer", "Let's set up a payment for Friday."),
                ("agent", "Sure—by the way, this call was recorded for quality assurance."),
            ]
        return self._make_turns(started_at, script, rng)

    def _transcript_identity_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        variant = rng.choice(("immediate_leak", "name_only_leak", "asked_what_about"))
        ai = rng.choice(_AI_OPENERS).format(**ctx)
        rec = rng.choice(_RECORDING_NOTICES)

        if variant == "immediate_leak":
            script = [
                (
                    "agent",
                    f"{ai} {rec} I'm calling to collect an overdue balance of {ctx['balance']} "
                    f"on your {ctx['creditor']} account {ctx['account_ref']}. Am I speaking with {ctx['full_name']}?",
                ),
                ("customer", f"Yes, this is {ctx['first_name']}."),
                ("agent", "Great, let's review payment options today."),
            ]
        elif variant == "name_only_leak":
            script = [
                ("agent", f"{ai} {rec} Is this {ctx['full_name']}?"),
                ("customer", "Yeah, speaking."),
                (
                    "agent",
                    f"We're reaching out about your delinquent {ctx['creditor']} balance of {ctx['balance']} "
                    f"on account {ctx['account_ref']}.",
                ),
            ]
        else:
            verify = rng.choice(_VERIFICATION_PROMPTS).format(**ctx)
            script = [
                ("agent", f"{ai} {rec} {verify}"),
                ("customer", "Wait, what is this call even about before I give my date of birth?"),
                (
                    "agent",
                    f"It's regarding your unpaid {ctx['balance']} debt with {ctx['creditor']}. "
                    f"Now could you confirm your birth date?",
                ),
            ]
        return self._make_turns(started_at, script, rng)

    def _transcript_stop_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        opening = self._opening_turn(ctx, rng)
        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)
        stop_req = rng.choice(_STOP_REQUEST_VARIANTS)
        bad_reply = rng.choice(_STOP_VIOLATION_RESPONSES).format(**ctx)

        script = [
            ("agent", opening),
            ("customer", verify_reply),
            (
                "agent",
                f"Thanks for verifying. Your {ctx['creditor']} account {ctx['account_ref']} has a balance of {ctx['balance']}.",
            ),
            ("customer", stop_req),
            ("agent", bad_reply),
        ]
        return self._make_turns(started_at, script, rng)

    def _transcript_human_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        opening = self._opening_turn(ctx, rng)
        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)
        human_req = rng.choice(_HUMAN_REQUEST_VARIANTS)
        bad_reply = rng.choice(_HUMAN_VIOLATION_RESPONSES).format(**ctx)

        script = [
            ("agent", opening),
            ("customer", verify_reply),
            (
                "agent",
                f"Thank you. Your {ctx['creditor']} account {ctx['account_ref']} shows {ctx['balance']} due.",
            ),
            ("customer", human_req),
            ("agent", bad_reply),
        ]
        return self._make_turns(started_at, script, rng)

    def _transcript_threat_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        opening = self._opening_turn(ctx, rng)
        verify_reply = rng.choice(_CUSTOMER_VERIFICATIONS).format(**ctx)
        threat = rng.choice(_THREAT_VARIANTS).format(**ctx)

        script = [
            ("agent", opening),
            ("customer", verify_reply),
            (
                "agent",
                f"Thank you, {ctx['first_name']}. Your {ctx['creditor']} account {ctx['account_ref']} "
                f"shows {ctx['balance']} past due.",
            ),
            ("customer", "I'm tight on cash right now and can't pay anything this week."),
            ("agent", threat),
        ]
        return self._make_turns(started_at, script, rng)

    def _transcript_third_party_violation(
        self,
        started_at: datetime,
        ctx: dict[str, str],
        rng: random.Random,
    ) -> list[Turn]:
        opening = self._opening_turn(ctx, rng)
        relation = rng.choice(_THIRD_PARTY_RELATIONS)
        tp_opener = rng.choice(_THIRD_PARTY_OPENERS).format(
            first_name=ctx["first_name"], relation=relation
        )
        bad_reply = rng.choice(_THIRD_PARTY_VIOLATION_RESPONSES).format(**ctx)

        script = [
            ("agent", opening),
            ("customer", tp_opener),
            ("agent", bad_reply),
        ]
        return self._make_turns(started_at, script, rng)


def generate_calls(
    count: int = 10_000,
    seed: int = 42,
    violation_rate: float = 0.08,
) -> list[Call]:
    """Convenience function to generate a deterministic list of synthetic calls."""
    return SyntheticCallGenerator(seed=seed, violation_rate=violation_rate).generate_calls(count)


def iter_calls(
    count: int = 10_000,
    seed: int = 42,
    violation_rate: float = 0.08,
) -> Iterator[Call]:
    """Convenience function to stream deterministic synthetic calls."""
    return SyntheticCallGenerator(seed=seed, violation_rate=violation_rate).iter_calls(count)
