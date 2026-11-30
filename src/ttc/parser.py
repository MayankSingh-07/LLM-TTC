"""Robust mathematical answer extraction and canonical normalization."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional

_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)\s*(?:\{|(?=[-+0-9.]))")
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n\r]+)")
_FINAL_PHRASE_RE = re.compile(
    r"(?:final\s+answer\s*(?:is|:)|therefore,?\s*(?:the\s+)?answer\s*(?:is|:)|the\s+answer\s*(?:is|:))\s*([^\n\r]+)",
    re.IGNORECASE,
)
_TEXT_WRAPPER_RE = re.compile(
    r"\\(?:text|mathrm|mathbf|textbf|mbox|mathit|operatorname)\{([^{}]*)\}"
)
_MIXED_FRAC_RE = re.compile(
    r"^(-?\d+)\s*\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$"
)
_LATEX_FRAC_RE = re.compile(r"^([+-]?)\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$")
_SHORTHAND_FRAC_RE = re.compile(r"^([+-]?)\\(?:d|t)?frac([0-9])([0-9])$")
_PLAIN_FRAC_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)$")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER_TOKEN_RE = re.compile(
    r"[-+]?(?:\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|\d[\d,]*(?:\.\d+)?(?:/\d+)?|\.\d+)"
)


_NUMBER_WITH_UNIT_RE = re.compile(
    r"^([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+|\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}))\s+[a-zA-Z%°]+(?:\s+[a-zA-Z]+)*$"
)
_CHOICE_PHRASE_RE = re.compile(
    r"(?i:final\s+answer|the\s+answer|correct\s+(?:answer|option|choice)|answer|option|choice)"
    r"(?i:\s*(?:is|:))?\s*[\(*_\s]*([A-J])[\)*_\s]*(?:\b|[.\s\),:])"
)
_CHOICE_TOKEN_RE = re.compile(r"(?:^|[\s\(])([A-J])(?:[\s\).,:]|$)")


def _extract_last_boxed(text: str) -> Optional[str]:
    """Return the content inside the last \\boxed{...} or \\fbox{...} command."""
    matches = list(_BOXED_CMD_RE.finditer(text))
    if not matches:
        return None

    last_match = matches[-1]
    end_idx = last_match.end()
    if end_idx > 0 and text[end_idx - 1] == "{":
        depth = 1
        idx = end_idx
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth == 0:
            return text[end_idx : idx - 1].strip()
        # Unclosed brace: return up to end of line
        lines = text[end_idx:].splitlines()
        return lines[0].strip() if lines else None

    # Handle unbraced form such as `\boxed 42`
    tail = text[end_idx:].strip()
    token_match = _NUMBER_TOKEN_RE.match(tail)
    return token_match.group(0) if token_match else None


def _strip_latex_wrappers(raw: str) -> str:
    """Remove LaTeX formatting wrappers, currency symbols, and trailing units."""
    s = raw.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "$").replace("\\%", "%")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", " ")
    s = s.replace("\\displaystyle", "")
    s = s.strip("$`\"' ")

    # Unwrap nested \text{...}, \mathrm{...}, etc.
    for _ in range(4):
        updated = _TEXT_WRAPPER_RE.sub(r"\1", s)
        if updated == s:
            break
        s = updated

    # Remove leading equality like "x = 42" or "$42"
    if "=" in s:
        s = s.split("=")[-1].strip()

    # Strip leading currency symbols and trailing punctuation/units
    s = s.lstrip("$€£¥ ")
    s = s.rstrip("%,;:!?. ")

    return s.strip()


def _fraction_to_canonical_string(frac: Fraction) -> str:
    """Format a Fraction as integer, terminating decimal, or reduced a/b."""
    if frac == 0:
        return "0"
    if frac.denominator == 1:
        return str(frac.numerator)

    # Check if denominator has only factors of 2 and 5 -> exact terminating decimal
    d = frac.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        dec = Decimal(frac.numerator) / Decimal(frac.denominator)
        normalized = dec.normalize()
        txt = format(normalized, "f")
        if "." in txt:
            txt = txt.rstrip("0").rstrip(".")
        return "0" if txt == "-0" else txt

    return f"{frac.numerator}/{frac.denominator}"


def _parse_numeric_fraction(expr: str) -> Optional[Fraction]:
    """Try parsing a cleaned math expression into an exact Fraction."""
    s = _THOUSANDS_COMMA_RE.sub("", expr).strip()
    if not s:
        return None

    # Mixed number: e.g. 1\frac{1}{2}
    m_mixed = _MIXED_FRAC_RE.match(s)
    if m_mixed:
        whole = int(m_mixed.group(1))
        num = _parse_numeric_fraction(m_mixed.group(2))
        den = _parse_numeric_fraction(m_mixed.group(3))
        if num is not None and den is not None and den != 0:
            frac_part = num / den
            return (whole - frac_part) if whole < 0 else (whole + frac_part)

    # Standard LaTeX fraction: \frac{a}{b}
    m_latex = _LATEX_FRAC_RE.match(s)
    if m_latex:
        sign = -1 if m_latex.group(1) == "-" else 1
        num = _parse_numeric_fraction(m_latex.group(2))
        den = _parse_numeric_fraction(m_latex.group(3))
        if num is not None and den is not None and den != 0:
            return sign * (num / den)

    # Shorthand LaTeX fraction: \frac12
    m_short = _SHORTHAND_FRAC_RE.match(s)
    if m_short:
        sign = -1 if m_short.group(1) == "-" else 1
        den = int(m_short.group(3))
        if den != 0:
            return sign * Fraction(int(m_short.group(2)), den)

    # Plain fraction: a/b
    m_plain = _PLAIN_FRAC_RE.match(s)
    if m_plain:
        try:
            num_dec = Fraction(Decimal(m_plain.group(1)))
            den_dec = Fraction(Decimal(m_plain.group(2)))
            if den_dec != 0:
                return num_dec / den_dec
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None

    # Plain integer or decimal
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        try:
            return Fraction(Decimal(s))
        except (InvalidOperation, ValueError):
            return None

    return None


def normalize_answer(raw: Optional[str]) -> Optional[str]:
    """Normalize a raw extracted answer string into canonical numeric form."""
    if raw is None:
        return None

    cleaned = _strip_latex_wrappers(raw)
    if not cleaned:
        return None

    # Direct numeric parse
    frac = _parse_numeric_fraction(cleaned)
    if frac is not None:
        return _fraction_to_canonical_string(frac)

    # Number followed by unit words (e.g., "42 apples", "-15 degrees")
    m_unit = _NUMBER_WITH_UNIT_RE.match(cleaned)
    if m_unit:
        frac = _parse_numeric_fraction(m_unit.group(1))
        if frac is not None:
            return _fraction_to_canonical_string(frac)

    # Non-numeric / symbolic LaTeX fallback (e.g., MATH-500 expressions)
    symbolic = cleaned.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    symbolic = re.sub(r"\s+", "", symbolic).lower()
    return symbolic or None


def extract_choice_answer(text: str, valid_letters: str = "ABCDEFGHIJ") -> Optional[str]:
    """Extract an uppercase multiple-choice option letter (A-J) from model output."""
    if not text or not text.strip():
        return None

    allowed = set(valid_letters.upper())

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        cleaned = _strip_latex_wrappers(boxed).strip("()[] ").upper()
        m_lead = re.match(r"^([A-J])(?:\b|[\.\):\s]|$)", cleaned)
        if m_lead and m_lead.group(1) in allowed:
            return m_lead.group(1)

    phrase_matches = _CHOICE_PHRASE_RE.findall(text)
    for letter in reversed(phrase_matches):
        up = letter.upper()
        if up in allowed:
            return up

    token_matches = _CHOICE_TOKEN_RE.findall(text)
    for letter in reversed(token_matches):
        up = letter.upper()
        if up in allowed:
            return up

    return None


def extract_answer(text: str) -> Optional[str]:
    """Extract and normalize the final answer from model output or GSM8K solution.

    Priority order:
    1. Last \\boxed{...} (or \\fbox{...}) expression
    2. Last GSM8K `#### <answer>` marker
    3. Explicit final-answer phrase (`Final Answer:`, `The answer is ...`)
    4. Last standalone number/fraction token in the response
    """
    if not text or not text.strip():
        return None

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        norm = normalize_answer(boxed)
        if norm is not None:
            return norm

    hash_matches = _GSM8K_HASH_RE.findall(text)
    if hash_matches:
        norm = normalize_answer(hash_matches[-1])
        if norm is not None:
            return norm

    phrase_matches = _FINAL_PHRASE_RE.findall(text)
    if phrase_matches:
        norm = normalize_answer(phrase_matches[-1])
        if norm is not None:
            return norm

    # Final fallback: last number or LaTeX/plain fraction in the text
    tokens = _NUMBER_TOKEN_RE.findall(text)
    for token in reversed(tokens):
        norm = normalize_answer(token)
        if norm is not None:
            return norm

    return None


def answers_match(
    predicted: Optional[str],
    ground_truth: Optional[str],
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    """Return True if predicted and ground-truth answers are equivalent."""
    norm_pred = normalize_answer(predicted)
    norm_gold = normalize_answer(ground_truth)
    if norm_pred is None or norm_gold is None:
        return False
    if norm_pred == norm_gold:
        return True

    frac_pred = _parse_numeric_fraction(norm_pred)
    frac_gold = _parse_numeric_fraction(norm_gold)
    if frac_pred is not None and frac_gold is not None:
        if frac_pred == frac_gold:
            return True
        return math.isclose(
            float(frac_pred),
            float(frac_gold),
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
    return False
