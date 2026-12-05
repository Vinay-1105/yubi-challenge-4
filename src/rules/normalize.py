"""Shared text normalization and clause-scoped negation helpers for policy rules."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Collapse runs of punctuation (including mixed runs like ",??" or "...!!") outside numbers.
_REPEATED_PUNCT_RE = re.compile(r"(?<!\d)([.,!?;:]{2,})(?!\d)")
_WHITESPACE_RE = re.compile(r"\s+")

# Filler tokens: strip filler words (with attached punctuation/commas) while preserving
# legitimate uses such as "like" as a verb/preposition ("would you like...").
_FILLER_RE = re.compile(
    r"(?:"
    r",?\s*\b(?:um|uh|er|you\s+know|i\s+mean|basically)\b\s*,?"
    r"|,\s*\blike\b\s*,?"
    r"|\blike\s*,\s*"
    r")",
    re.IGNORECASE,
)

# Strip non-numeric clause/word-boundary punctuation for word-sequence matching while
# preserving apostrophes, hyphens, slashes, currency symbols, and numbers ($310.00).
_NON_WORD_PUNCT_RE = re.compile(r"(?<!\d)[.,](?!\d)|[!?;:—]+|--")

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,;.!?—]|--|\b(?:but|and|so)\b)",
    re.IGNORECASE,
)

_NEGATION_TOKEN_RE = re.compile(
    r"\b(?:not|n't|never|no|neither|nor|without|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|won't|can't|cannot)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text representations paired with index mappings back to original text."""

    normalized: str
    clausal: str
    original: str
    clean_to_clausal: tuple[int, ...]
    clausal_to_orig: tuple[int, ...]

    def original_span(self, start: int, end: int) -> str:
        """Return the original-text slice corresponding to [start, end) in `normalized`."""
        if (
            not self.clean_to_clausal
            or not self.clausal_to_orig
            or start >= len(self.clean_to_clausal)
            or start >= end
        ):
            return self.original
        c_start = self.clean_to_clausal[max(0, start)]
        c_end = self.clean_to_clausal[min(len(self.clean_to_clausal) - 1, max(start, end - 1))]
        orig_start = self.clausal_to_orig[min(len(self.clausal_to_orig) - 1, c_start)]
        orig_end = self.clausal_to_orig[min(len(self.clausal_to_orig) - 1, c_end)] + 1
        return self.original[orig_start:orig_end]


def _apply_step_with_map(
    text: str,
    char_map: list[int],
    pattern: re.Pattern[str],
    replacement_fn,
) -> tuple[str, list[int]]:
    """Apply regex substitution while maintaining index mapping into the prior string."""
    out_chars: list[str] = []
    out_map: list[int] = []
    pos = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start > pos:
            out_chars.append(text[pos:start])
            out_map.extend(char_map[pos:start])
        rep = replacement_fn(match)
        if rep:
            anchor = (
                char_map[start]
                if start < len(char_map)
                else (char_map[-1] if char_map else 0)
            )
            out_chars.append(rep)
            out_map.extend([anchor] * len(rep))
        pos = end
    if pos < len(text):
        out_chars.append(text[pos:])
        out_map.extend(char_map[pos:])
    return "".join(out_chars), out_map


def _collapse_punct_cluster(match: re.Match[str]) -> str:
    cluster = match.group(1)
    for strong in ("?", "!", ";", ".", ",", ":"):
        if strong in cluster:
            return strong
    return cluster[0]


def normalize(text: str) -> NormalizedText:
    """Normalize transcript text (NFKC, lowercase, punctuation collapse, filler removal).

    Produces:
      - `clausal`: keeps single clause punctuation (`, ; . ! ?`) for clause-scoped negation.
      - `normalized`: strips non-numeric phrase-breaking punctuation so multi-word
        patterns remain resilient to mid-sentence ASR punctuation noise.
    """
    nfkc_chars: list[str] = []
    nfkc_map: list[int] = []
    for orig_idx, ch in enumerate(text):
        decomposed = unicodedata.normalize("NFKC", ch).lower()
        for dch in decomposed:
            nfkc_chars.append(dch)
            nfkc_map.append(orig_idx)

    cur = "".join(nfkc_chars)
    cmap = nfkc_map

    cur, cmap = _apply_step_with_map(cur, cmap, _REPEATED_PUNCT_RE, _collapse_punct_cluster)
    cur, cmap = _apply_step_with_map(cur, cmap, _FILLER_RE, lambda _m: " ")
    cur, cmap = _apply_step_with_map(cur, cmap, _WHITESPACE_RE, lambda _m: " ")

    l_trim = len(cur) - len(cur.lstrip())
    r_trim = len(cur.rstrip())
    clausal = cur[l_trim:r_trim]
    clausal_to_orig = cmap[l_trim:r_trim]

    # Build punctuation-clean view indexed back into `clausal`.
    identity_map = list(range(len(clausal)))
    clean, c_map = _apply_step_with_map(
        clausal, identity_map, _NON_WORD_PUNCT_RE, lambda _m: " "
    )
    clean, c_map = _apply_step_with_map(clean, c_map, _WHITESPACE_RE, lambda _m: " ")

    cl_l = len(clean) - len(clean.lstrip())
    cl_r = len(clean.rstrip())
    clean = clean[cl_l:cl_r]
    c_map = c_map[cl_l:cl_r]

    return NormalizedText(
        normalized=clean,
        clausal=clausal,
        original=text,
        clean_to_clausal=tuple(c_map),
        clausal_to_orig=tuple(clausal_to_orig),
    )


def has_clause_negation_before(nt: NormalizedText, clean_match_start: int) -> bool:
    """Return True if a negation token appears in the same clause before clean_match_start."""
    if not nt.clean_to_clausal:
        return False
    clausal_pos = nt.clean_to_clausal[min(clean_match_start, len(nt.clean_to_clausal) - 1)]
    prefix = nt.clausal[:clausal_pos]
    parts = _CLAUSE_SPLIT_RE.split(prefix)
    clause_prefix = parts[-1] if parts else prefix
    return bool(_NEGATION_TOKEN_RE.search(clause_prefix))


def matches_unnegated(nt: NormalizedText, pattern: re.Pattern[str]) -> re.Match[str] | None:
    """Return the first regex match on `nt.normalized` not negated in its clause."""
    for match in pattern.finditer(nt.normalized):
        if not has_clause_negation_before(nt, match.start()):
            return match
    return None
