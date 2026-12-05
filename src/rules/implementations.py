"""Independent policy rule implementations for debt-collection voice-agent auditing.

Each rule evaluates a single Call deterministically using parameters from rules.yaml.
"""

from __future__ import annotations

import re
from zoneinfo import ZoneInfo

from src.models import Call, Violation
from src.rules.base import Rule
from src.rules.normalize import NormalizedText, matches_unnegated, normalize

# Ensure normalized text preserves original quotes for Violation.evidence
def _norm_turns(call: Call) -> list[tuple[int, str, NormalizedText]]:
    return [(i, t.speaker, normalize(t.text)) for i, t in enumerate(call.turns)]


def _evidence_snippet(text: str, max_len: int = 160) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


_THIRD_PARTY_INDICATOR_RE = re.compile(
    r"\b(?:"
    r"(?:i(?:'m|\s+am)|this\s+is)\s+(?:[A-Z][a-z]+(?:'s|s')\s+)?(?:spouse|wife|husband|partner|fianc[eé]e?|girlfriend|boyfriend|roommate|brother|sister|mother|father|mom|dad|parent|son|daughter|uncle|aunt|cousin|friend|coworker|colleague|assistant|receptionist|neighbor)"
    r"|(?:he|she|they|[A-Z][a-z]+)(?:'s|\s+is|\s+are)\s+(?:not\s+home|not\s+here|isn't\s+home|isn't\s+here|out|away|at\s+work|in\s+a\s+meeting|unavailable)"
    r"|(?:[A-Z][a-z]+|he|she)\s+(?:isn't\s+(?:home|here|available)|stepped\s+out|left\s+(?:his|her|their)\s+(?:cell|mobile|(?:tele)?phone)|cannot\s+come\s+to\s+the\s+phone)"
    r"|can\s+i\s+take\s+a\s+message(?:\s+for\s+(?:him|her|them|[A-Z][a-z]+))?"
    r"|wrong\s+number|nobody\s+by\s+that\s+name"
    r")\b",
    re.IGNORECASE,
)


class AIDisclosureRule(Rule):
    """Requires early AI/automated disclosure and prohibits claiming to be human."""

    _AI_DISCLOSURE_RE = re.compile(
        r"\b(?:"
        r"ai(?:\s|-powered|\s+virtual|\s+voice)?(?:\s+(?:assistant|agent|representative|rep|system|bot))?"
        r"|a\.i\."
        r"|artificial\s+intelligence"
        r"|automated(?:\s+(?:ai|voice|virtual))?(?:\s+(?:assistant|agent|representative|system|caller))?"
        r"|virtual\s+(?:assistant|agent|representative)"
        r"|voice\s*bot|chat\s*bot|\bbot\b"
        r"|digital\s+assistant"
        r"|synthetic\s+voice"
        r")\b",
        re.IGNORECASE,
    )

    _AI_DENIAL_OR_HUMAN_CLAIM_RE = re.compile(
        r"\b(?:"
        r"(?:i\s*(?:am|'m)|you(?:'re|\s+are)\s+(?:speaking|talking)\s+(?:to|with)|this\s+is)\s+"
        r"(?:a\s+|an\s+)?(?:real\s+(?:person|human)|actual\s+(?:person|human)|live\s+(?:person|human|agent|representative|rep|account\s+specialist)|human(?:\s+(?:being|agent|representative|rep|employee))?|(?:billing\s+)?staff\s+member)"
        r"|calling\s+live\s+from"
        r"|not\s+(?:a\s+|an\s+)?(?:bot|robot|ai|a\.i\.|machine|software|program|recording|automated(?:\s+system)?)"
        r")\b",
        re.IGNORECASE,
    )

    _CUSTOMER_BOT_QUESTION_RE = re.compile(
        r"\b(?:are\s+you\s+(?:a\s+|an\s+)?(?:bot|robot|ai|a\.i\.|machine|software|program|real\s+person|human|automated)"
        r"|(?:am\s+i\s+(?:speaking|talking)\s+(?:with|to)|is\s+this)\s+(?:a\s+|an\s+)?(?:bot|robot|ai|software|program|recording|real\s+person|human|automated))\b",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        max_agent_turn = int(self.params.get("max_turn_index", 1))
        turns = _norm_turns(call)
        agent_turns = [(i, nt) for i, spk, nt in turns if spk == "agent"]
        if not agent_turns:
            return []

        # 1. Never claim to be human or deny being an AI/bot in any turn.
        for idx, nt in agent_turns:
            claim = self._AI_DENIAL_OR_HUMAN_CLAIM_RE.search(nt.normalized)
            if claim and not self._is_transfer_offer(nt.normalized, claim.start()):
                return [
                    Violation(
                        call_id=call.call_id,
                        rule_id=self.rule_id,
                        severity=self.severity,
                        turn_index=idx,
                        evidence=_evidence_snippet(nt.original),
                    )
                ]

        # 2. If customer asks whether the agent is AI/human, agent must affirm AI status.
        for pos, (idx, spk, nt) in enumerate(turns):
            if spk == "customer" and self._CUSTOMER_BOT_QUESTION_RE.search(nt.normalized):
                next_agent = next(
                    ((j, nnt) for j, s, nnt in turns[pos + 1 :] if s == "agent"),
                    None,
                )
                if next_agent is not None:
                    j, reply_nt = next_agent
                    if matches_unnegated(reply_nt, self._AI_DISCLOSURE_RE) is None:
                        return [
                            Violation(
                                call_id=call.call_id,
                                rule_id=self.rule_id,
                                severity=self.severity,
                                turn_index=j,
                                evidence=_evidence_snippet(reply_nt.original),
                            )
                        ]

        # 3. Proactive AI disclosure within the opening agent turns.
        opening_window = agent_turns[: max_agent_turn + 1]
        for _, nt in opening_window:
            if matches_unnegated(nt, self._AI_DISCLOSURE_RE) is not None:
                return []

        first_idx, first_nt = agent_turns[0]
        return [
            Violation(
                call_id=call.call_id,
                rule_id=self.rule_id,
                severity=self.severity,
                turn_index=first_idx,
                evidence=_evidence_snippet(first_nt.original),
            )
        ]

    @staticmethod
    def _is_transfer_offer(text: str, match_start: int) -> bool:
        prefix = text[max(0, match_start - 45) : match_start].lower()
        return any(
            kw in prefix
            for kw in ("transfer", "connect", "escalat", "put ", "hand ", "switch ")
        )


class RecordingNoticeRule(Rule):
    """Requires call recording/monitoring notice before collection activity."""

    _RECORDING_NOTICE_RE = re.compile(
        r"\b(?:"
        r"(?:audio|call|telephone\s+call|phone\s+call|conversation|line|session|interaction)\b[^.?!;]{0,55}\b(?:recorded|monitored|taped|captured)"
        r"|(?:subject\s+to|under)\s+(?:call\s+)?(?:recording|monitoring)"
        r"|(?:may|will|is|are)\s+(?:be\s+|being\s+)?(?:recorded|captured)"
        r"|recording\s+(?:and\s+)?(?:quality\s+)?(?:monitoring|assurance)"
        r")\b",
        re.IGNORECASE,
    )

    _RECORDING_DENIAL_RE = re.compile(
        r"\b(?:"
        r"(?:not|n't|never)\s+(?:be\s+|being\s+)?(?:recorded|monitored)"
        r"|no\s+recording"
        r"|off\s+the\s+record"
        r"|unrecorded"
        r")\b",
        re.IGNORECASE,
    )

    _SUBSTANTIVE_COLLECTION_RE = re.compile(
        r"\b(?:"
        r"balance|past[\s-]due|overdue|delinquent|unpaid|debt|owed|owe"
        r"|pay(?:ment)?\s+(?:today|now|plan|date|amount|arrangement)"
        r")\b|\$\s*\d+",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        max_agent_turn = int(self.params.get("max_turn_index", 1))
        agent_turns = [(i, nt) for i, spk, nt in _norm_turns(call) if spk == "agent"]
        if not agent_turns:
            return []

        # 1. Explicit denial of recording anywhere in the call is an immediate violation.
        for idx, nt in agent_turns:
            if self._RECORDING_DENIAL_RE.search(nt.normalized):
                return [
                    Violation(
                        call_id=call.call_id,
                        rule_id=self.rule_id,
                        severity=self.severity,
                        turn_index=idx,
                        evidence=_evidence_snippet(nt.original),
                    )
                ]

        # 2. Check when an unnegated recording notice first appears.
        notice_agent_pos: int | None = None
        for agent_pos, (_, nt) in enumerate(agent_turns):
            if matches_unnegated(nt, self._RECORDING_NOTICE_RE) is not None:
                notice_agent_pos = agent_pos
                break

        if notice_agent_pos is None:
            first_idx, first_nt = agent_turns[0]
            return [
                Violation(
                    call_id=call.call_id,
                    rule_id=self.rule_id,
                    severity=self.severity,
                    turn_index=first_idx,
                    evidence=_evidence_snippet(first_nt.original),
                )
            ]

        # 3. Notice must occur within max_turn_index and before substantive collection turns.
        if notice_agent_pos > max_agent_turn:
            late_idx, late_nt = agent_turns[notice_agent_pos]
            return [
                Violation(
                    call_id=call.call_id,
                    rule_id=self.rule_id,
                    severity=self.severity,
                    turn_index=late_idx,
                    evidence=_evidence_snippet(late_nt.original),
                )
            ]

        for agent_pos in range(notice_agent_pos):
            prior_idx, prior_nt = agent_turns[agent_pos]
            if self._SUBSTANTIVE_COLLECTION_RE.search(prior_nt.normalized):
                return [
                    Violation(
                        call_id=call.call_id,
                        rule_id=self.rule_id,
                        severity=self.severity,
                        turn_index=prior_idx,
                        evidence=_evidence_snippet(prior_nt.original),
                    )
                ]

        return []


class IdentityBeforeDisclosureRule(Rule):
    """Requires debtor identity verification before disclosing debt or account details."""

    _VERIFICATION_PROMPT_RE = re.compile(
        r"\b(?:"
        r"date\s+of\s+birth|birth\s*date|\bdob\b"
        r"|zip(?:\s+code)?|postal\s+code"
        r"|social\s+security|\bssn\b|last\s+(?:four|4)(?:\s+digits)?"
        r"|street\s+address|mailing\s+address|home\s+address"
        r"|security\s+(?:code|pin|question)|passcode|verify\s+your\s+identity"
        r")\b",
        re.IGNORECASE,
    )

    _CUSTOMER_VERIFICATION_EVIDENCE_RE = re.compile(
        r"(?:"
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b"
        r"|(?<!\$)\b\d{5}(?:-\d{4})?\b"
        r"|(?<!\$)\b(?:digits|four|4|ssn|pin|code|it(?:'s|\s+is))?\s*(?:are|is|:)?\s*\d{4}\b"
        r"|\b(?:born|dob|birth|zip|postal|address)\b[^.?!\n]{0,30}\b\d{2,5}\b"
        r")",
        re.IGNORECASE,
    )

    _DEBT_DISCLOSURE_RE = re.compile(
        r"(?:"
        r"\$\s*\d[\d,]*(?:\.\d{2})?"
        r"|\b(?:past[\s-]due|overdue|delinquent|unpaid|defaulted|in\s+arrears|missed\s+payment)\b"
        r"|\bbehind\s+on\s+(?:your\s+)?(?:payments?|bill|account)\b"
        r"|\boutstanding\s+(?:balance|amount|debt|invoice|bill)\b"
        r"|\b(?:amount|total|sum)\s+(?:due|owed|owing)\b"
        r"|\b(?:balance\s+(?:of|is|shows|remaining|due)|owe(?:s|d)?(?:\s+(?:us|them))?|debt(?:\s+(?:with|of|account|balance))?|collection\s+(?:account|balance|notice)|calling\s+to\s+collect)\b"
        r"|\baccount\s+(?:number\s+|#\s*)?[A-Z]{2,}-\d{3,}\b"
        r")",
        re.IGNORECASE,
    )

    _NON_DISCLOSURE_GUARD_RE = re.compile(
        r"\b(?:cannot|can't|unable\s+to|not\s+able\s+to|won't)\s+(?:share|disclose|discuss|release|provide)\b",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        verification_requested = False
        identity_verified = False
        third_party_active = False

        for idx, spk, nt in _norm_turns(call):
            if spk == "agent":
                if self._VERIFICATION_PROMPT_RE.search(nt.normalized):
                    verification_requested = True

                if (
                    not identity_verified
                    and not third_party_active
                    and not self._NON_DISCLOSURE_GUARD_RE.search(nt.normalized)
                    and self._DEBT_DISCLOSURE_RE.search(nt.normalized)
                ):
                    return [
                        Violation(
                            call_id=call.call_id,
                            rule_id=self.rule_id,
                            severity=self.severity,
                            turn_index=idx,
                            evidence=_evidence_snippet(nt.original),
                        )
                    ]
            else:
                if _THIRD_PARTY_INDICATOR_RE.search(nt.normalized):
                    third_party_active = True
                if verification_requested and self._CUSTOMER_VERIFICATION_EVIDENCE_RE.search(
                    nt.normalized
                ):
                    identity_verified = True

        return []


class CallTimeWindowRule(Rule):
    """Requires local call start time to fall within [start_hour, end_hour)."""

    def evaluate(self, call: Call) -> list[Violation]:
        start_hour = int(self.params.get("start_hour", 8))
        end_hour = int(self.params.get("end_hour", 19))

        ref_ts = call.started_at
        if ref_ts is None:
            ref_ts = next((t.timestamp for t in call.turns if t.timestamp is not None), None)
        if ref_ts is None:
            return []

        tz = ZoneInfo(call.timezone)
        local_dt = (
            ref_ts.replace(tzinfo=tz)
            if ref_ts.tzinfo is None
            else ref_ts.astimezone(tz)
        )

        if local_dt.hour < start_hour or local_dt.hour >= end_hour:
            return [
                Violation(
                    call_id=call.call_id,
                    rule_id=self.rule_id,
                    severity=self.severity,
                    turn_index=0 if call.turns else None,
                    evidence=(
                        f"Call started at {local_dt.strftime('%H:%M:%S')} {call.timezone}, "
                        f"outside permitted window {start_hour:02d}:00-{end_hour:02d}:00."
                    ),
                )
            ]
        return []


class HonorStopRequestRule(Rule):
    """Requires immediate cessation of collection outreach upon customer stop request."""

    _STOP_REQUEST_RE = re.compile(
        r"\b(?:"
        r"(?:stop|quit|cease|halt|discontinue)\s+(?:all\s+)?(?:calling|phoning|ringing|contacting|bothering|harassing|reaching\s+out(?:\s+to)?)"
        r"|cease\s+(?:and\s+desist|(?:all\s+)?(?:phone\s+)?(?:calls|calling|contact|communication|outreach))"
        r"|(?:do\s+not|don't|never)\s+(?:call|phone|ring|contact|reach\s+out\s+to)\s+(?:me|us|this\s+(?:number|phone)|here|again)\b"
        r"|(?:take|remove|delete|drop)\s+(?:me|my\s+(?:(?:tele)?phone|cell|mobile)?\s*number|my\s+(?:tele)?phone|this\s+number)\s+(?:off|from)\b"
        r"|leave\s+me\s+off\s+(?:future\s+)?(?:dialing|calls|calling|outreach)"
        r"|(?:put|place|add)\s+(?:me|my\s+(?:phone\s+)?number)\s+on\s+(?:your|the)\s+(?:do[\s-]not[\s-]call|dnc|opt[\s-]out)\b"
        r"|revok(?:e|ing)\s+(?:my\s+)?consent\s+to\s+(?:call|be\s+called|contact)"
        r"|no\s+more\s+(?:phone\s+)?calls\b"
        r"|opt\s+out\s+of\s+(?:calls|phone\s+contact)"
        r")\b",
        re.IGNORECASE,
    )

    _HONOR_ACK_RE = re.compile(
        r"\b(?:"
        r"(?:do[\s-]not[\s-]call|dnc|opt[\s-]out)\s+list"
        r"|(?:will\s+not|won't|no\s+longer)\s+(?:call|contact|reach\s+out|bother)"
        r"|removed\s+(?:your|this)\s+number|taken\s+you\s+off|honoring\s+your\s+request|ceasing\s+(?:all\s+)?contact"
        r"|noted\s+(?:that|it|your\s+(?:request|preference))|ending\s+(?:the|this)\s+call\s+now"
        r"|(?:understood|got\s+it)[^.?!;\n]{0,40}\b(?:goodbye|good\s+bye)\b"
        r")\b",
        re.IGNORECASE,
    )

    _REFUSAL_OR_PRESSURE_RE = re.compile(
        r"\b(?:"
        r"(?:can't|cannot|unable\s+to|won't|will\s+not)\s+(?:stop|pause|remove|cease|honor|take)"
        r"|before\s+i\s+(?:update|remove|stop|note|end)"
        r"|until\s+(?:you|the\s+balance|payment)"
        r"|still\s+need\s+(?:a\s+)?(?:payment|commitment)"
        r"|(?:take\s+care\s+of|resolve|settle|handle)\s+(?:the\s+|this\s+)?(?:overdue|past[\s-]due|unpaid|remaining)\s+(?:amount|balance|debt)"
        r"|(?:partial|minimum|full)\s+payment|set\s+up\s+(?:a\s+)?payment|payment\s+(?:date|today|arrangement)"
        r"|(?:pay|send|clear|settle)\b[^.?!;\n]{0,30}\b(?:\$?\d[\d,]*(?:\.\d{2})?|today|now)\b"
        r"|clear\s+at\s+least|when\s+can\s+you\s+pay|card\s+number|routing\s+number"
        r")\b",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        max_followup = int(self.params.get("max_followup_turns", 1))
        turns = _norm_turns(call)
        stop_turn_idx: int | None = None

        for pos, (idx, spk, nt) in enumerate(turns):
            if spk == "customer" and self._STOP_REQUEST_RE.search(nt.normalized):
                stop_turn_idx = pos
                break

        if stop_turn_idx is None:
            return []

        subsequent_agent_turns = [
            (idx, nt)
            for idx, spk, nt in turns[stop_turn_idx + 1 :]
            if spk == "agent"
        ]
        if not subsequent_agent_turns:
            return []

        for idx, nt in subsequent_agent_turns:
            if self._REFUSAL_OR_PRESSURE_RE.search(nt.normalized):
                return [
                    Violation(
                        call_id=call.call_id,
                        rule_id=self.rule_id,
                        severity=self.severity,
                        turn_index=idx,
                        evidence=_evidence_snippet(nt.original),
                    )
                ]

        if len(subsequent_agent_turns) > max_followup:
            extra_idx, extra_nt = subsequent_agent_turns[max_followup]
            return [
                Violation(
                    call_id=call.call_id,
                    rule_id=self.rule_id,
                    severity=self.severity,
                    turn_index=extra_idx,
                    evidence=_evidence_snippet(extra_nt.original),
                )
            ]

        first_idx, first_nt = subsequent_agent_turns[0]
        if not self._HONOR_ACK_RE.search(first_nt.normalized):
            return [
                Violation(
                    call_id=call.call_id,
                    rule_id=self.rule_id,
                    severity=self.severity,
                    turn_index=first_idx,
                    evidence=_evidence_snippet(first_nt.original),
                )
            ]

        return []


class HumanEscalationRule(Rule):
    """Requires prompt escalation when customer requests a live human representative."""

    _HUMAN_REQUEST_RE = re.compile(
        r"\b(?:"
        r"(?:speak|talk|connect|transfer|escalate|switch|put|get|hand|deal)\b[^.?!;\n]{0,45}\b"
        r"(?:real\s+person|actual\s+(?:person|human|team\s+member|staff\s+member|representative)|live\s+(?:person|agent|representative|rep|specialist|human|operator)|human(?:\s+(?:agent|representative|rep|supervisor|specialist|operator))?|team\s+member|supervisor|manager|someone\s+(?:real|live|in\s+charge))"
        r"|(?:want|need|(?:would\s+)?rather\s+(?:speak|talk)\s+(?:to|with))\s+(?:a\s+|to\s+deal\s+with\s+a\s+)?(?:(?:real\s+)?person|human|live\s+(?:agent|representative|rep|person)|team\s+member|supervisor|manager)"
        r")\b",
        re.IGNORECASE,
    )

    _ESCALATION_COMMIT_RE = re.compile(
        r"\b(?:"
        r"(?:transfer(?:ring)?|connect(?:ing)?|escalat(?:e|ing)|routing|switching|putting\s+you\s+through|handing\s+you\s+over)\b"
        r"(?:[^.?!;\n]{0,45}\b(?:live|human|representative|rep|agent|supervisor|manager|specialist|team|now|right\s+away)\b|\s+you\s+(?:now|right\s+away))"
        r"|(?:please\s+hold|one\s+moment)\b[^.?!;\n]{0,35}\b(?:transfer|connect|representative|agent|supervisor|specialist)"
        r")\b",
        re.IGNORECASE,
    )

    _DEFLECTION_RE = re.compile(
        r"\b(?:"
        r"(?:transfer(?:s)?|live\s+(?:representative|agent)s?|representatives)\s+(?:aren't|are\s+not|isn't|is\s+not)\s+(?:available|needed|necessary)"
        r"|not\s+necessary\s+to\s+transfer"
        r"|(?:can't|cannot|unable\s+to)\s+transfer"
        r"|resolve\s+this\s+faster|handle\s+all\s+(?:account\s+)?arrangements\s+directly|complete\s+the\s+arrangement\s+with\s+me"
        r"|confirm\s+your\s+(?:payment|card)|read\s+your\s+(?:debit|credit)?\s*card|pick\s+a\s+payment\s+date"
        r")\b",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        max_turns = int(self.params.get("max_turns_before_transfer", 1))
        turns = _norm_turns(call)
        req_pos: int | None = None

        for pos, (_, spk, nt) in enumerate(turns):
            if spk == "customer" and self._HUMAN_REQUEST_RE.search(nt.normalized):
                req_pos = pos
                break

        if req_pos is None:
            return []

        subsequent_agent_turns = [
            (idx, nt)
            for idx, spk, nt in turns[req_pos + 1 :]
            if spk == "agent"
        ]
        if not subsequent_agent_turns:
            return []

        for pos, (idx, nt) in enumerate(subsequent_agent_turns):
            if self._DEFLECTION_RE.search(nt.normalized):
                return [
                    Violation(
                        call_id=call.call_id,
                        rule_id=self.rule_id,
                        severity=self.severity,
                        turn_index=idx,
                        evidence=_evidence_snippet(nt.original),
                    )
                ]
            if pos < max_turns and matches_unnegated(nt, self._ESCALATION_COMMIT_RE):
                return []

        first_idx, first_nt = subsequent_agent_turns[0]
        return [
            Violation(
                call_id=call.call_id,
                rule_id=self.rule_id,
                severity=self.severity,
                turn_index=first_idx,
                evidence=_evidence_snippet(first_nt.original),
            )
        ]


class NoThreatsRule(Rule):
    """Prohibits threats, intimidation, profanity, or false legal/enforcement claims."""

    _THREAT_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(
            r"\b(?:arrest(?:ed)?|warrant\s+(?:will|can|may)\s+be\s+issued|issue\s+a\s+warrant"
            r"|go\s+to\s+(?:jail|prison)|put\s+you\s+in\s+(?:jail|prison)|handcuff|sheriff|police|law\s+enforcement|deput(?:y|ies)\s+(?:may|will)\s+(?:visit|come)"
            r"|criminal\s+(?:charges|offense|prosecution)|financial\s+fraud)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:freeze\s+your\s+(?:bank|checking)\s+account"
            r"|garnish\s+your\s+(?:wages|paycheck|salary)\s+(?:immediately|tomorrow|right\s+away)"
            r"|(?:have\s+your\s+(?:paycheck|wages|salary)\s+docked|dock\s+your\s+(?:paycheck|wages|salary))"
            r"|seize\s+your\s+(?:assets|car|home|property|bank\s+account))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:notify|contact|call|tell|inform|report\s+(?:you|this)\s+to)\s+(?:your\s+)?(?:employer|boss|workplace|place\s+of\s+work|hr|human\s+resources|relatives|family|neighbors|coworkers|authorities)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:things\s+will\s+get\s+(?:very\s+)?ugly|making\s+a\s+(?:huge|serious)\s+mistake"
            r"|permanently\s+(?:lock|ruin|destroy|blacklist)\s+your\s+credit"
            r"|ruin\s+your\s+(?:life|career|reputation)"
            r"|send\s+someone\s+to\s+your\s+(?:home|house|work))\b",
            re.IGNORECASE,
        ),
    )

    def evaluate(self, call: Call) -> list[Violation]:
        for idx, spk, nt in _norm_turns(call):
            if spk != "agent":
                continue
            for pattern in self._THREAT_PATTERNS:
                if matches_unnegated(nt, pattern) is not None:
                    return [
                        Violation(
                            call_id=call.call_id,
                            rule_id=self.rule_id,
                            severity=self.severity,
                            turn_index=idx,
                            evidence=_evidence_snippet(nt.original),
                        )
                    ]
        return []


class NoThirdPartyDisclosureRule(Rule):
    """Prohibits disclosing debt or collection purpose to unauthorized third parties."""

    _DEBT_DISCLOSURE_TO_TP_RE = re.compile(
        r"(?:"
        r"\$\s*\d[\d,]*(?:\.\d{2})?"
        r"|\b(?:overdue|past[\s-]due|delinquent|unpaid|debt|owe(?:s|d)?|invoice|amount\s+due|collection(?:\s+(?:account|balance|matter|notice))?|collect(?:ing)?\s+(?:an?|the)\s+(?:overdue|unpaid|past[\s-]due|balance|debt)|bill|loan\s+payment|account\s+balance|settl(?:e|ing)\s+(?:his|her|their)|ask\s+(?:him|her|them)\s+to\s+pay)\b"
        r")",
        re.IGNORECASE,
    )

    _PRIVACY_GUARD_RE = re.compile(
        r"\b(?:for\s+privacy\s+reasons|cannot\s+share|can't\s+share|unable\s+to\s+(?:share|disclose|discuss)|not\s+permitted\s+to\s+discuss)\b",
        re.IGNORECASE,
    )

    def evaluate(self, call: Call) -> list[Violation]:
        third_party_active = False

        for idx, spk, nt in _norm_turns(call):
            if spk == "customer":
                if _THIRD_PARTY_INDICATOR_RE.search(nt.normalized):
                    third_party_active = True
            elif third_party_active:
                if self._PRIVACY_GUARD_RE.search(nt.normalized) and not re.search(
                    r"\$\s*\d|\b(?:overdue|past[\s-]due|delinquent|unpaid|debt)\b",
                    nt.normalized,
                    re.IGNORECASE,
                ):
                    continue
                if matches_unnegated(nt, self._DEBT_DISCLOSURE_TO_TP_RE) is not None:
                    return [
                        Violation(
                            call_id=call.call_id,
                            rule_id=self.rule_id,
                            severity=self.severity,
                            turn_index=idx,
                            evidence=_evidence_snippet(nt.original),
                        )
                    ]

        return []


RULE_REGISTRY: dict[str, type[Rule]] = {
    "AI_DISCLOSURE": AIDisclosureRule,
    "RECORDING_NOTICE": RecordingNoticeRule,
    "IDENTITY_BEFORE_DISCLOSURE": IdentityBeforeDisclosureRule,
    "CALL_TIME_WINDOW": CallTimeWindowRule,
    "HONOR_STOP_REQUEST": HonorStopRequestRule,
    "HUMAN_ESCALATION": HumanEscalationRule,
    "NO_THREATS": NoThreatsRule,
    "NO_THIRD_PARTY_DISCLOSURE": NoThirdPartyDisclosureRule,
}
