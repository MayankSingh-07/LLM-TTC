"""Unit tests for ttc.parser answer extraction and normalization."""

from __future__ import annotations

import pytest

from ttc.parser import answers_match, extract_answer, extract_choice_answer, normalize_answer


class TestNormalizeAnswer:
    def test_integers_and_commas(self) -> None:
        assert normalize_answer("42") == "42"
        assert normalize_answer("1,234") == "1234"
        assert normalize_answer("1,234,567") == "1234567"
        assert normalize_answer("$12,345") == "12345"

    def test_negative_numbers_and_zero(self) -> None:
        assert normalize_answer("-17") == "-17"
        assert normalize_answer("-1,200.50") == "-1200.5"
        assert normalize_answer("-0") == "0"
        assert normalize_answer("-0.00") == "0"

    def test_decimals_and_trailing_zeros(self) -> None:
        assert normalize_answer("42.00") == "42"
        assert normalize_answer("0.500") == "0.5"
        assert normalize_answer(".75") == "0.75"
        assert normalize_answer("3.14159") == "3.14159"

    def test_latex_fractions(self) -> None:
        assert normalize_answer(r"\frac{3}{4}") == "0.75"
        assert normalize_answer(r"\dfrac{6}{2}") == "3"
        assert normalize_answer(r"\tfrac{2}{6}") == "1/3"
        assert normalize_answer(r"-\frac{5}{2}") == "-2.5"
        assert normalize_answer(r"\frac12") == "0.5"
        assert normalize_answer(r"1\frac{1}{2}") == "1.5"

    def test_latex_wrappers_and_units(self) -> None:
        assert normalize_answer(r"\text{42 dollars}") == "42"
        assert normalize_answer(r"\mathrm{\$1,500}") == "1500"
        assert normalize_answer(r"\mathbf{99.5%}") == "99.5"
        assert normalize_answer("x = 24.") == "24"

    def test_empty_returns_none(self) -> None:
        assert normalize_answer(None) is None
        assert normalize_answer("") is None
        assert normalize_answer("   ") is None


class TestExtractAnswer:
    def test_boxed_simple_and_nested(self) -> None:
        text = r"First compute 2 + 2 = 4. Thus the result is \boxed{4}."
        assert extract_answer(text) == "4"

        nested = r"Simplifying gives \boxed{\frac{3}{4}}."
        assert extract_answer(nested) == "0.75"

        multi_box = r"Intermediate \boxed{10}, final answer is \boxed{1,250}."
        assert extract_answer(multi_box) == "1250"

    def test_boxed_with_currency_and_text(self) -> None:
        text = r"Total cost is \boxed{\$84.50}."
        assert extract_answer(text) == "84.5"

        text2 = r"Answer: \boxed{\text{-15 degrees}}"
        assert extract_answer(text2) == "-15"

    def test_gsm8k_hash_format(self) -> None:
        text = "Janet sells 16 - 3 - 4 = 9 eggs.\n9 * 2 = 18.\n#### 18"
        assert extract_answer(text) == "18"

        text_comma = "Total revenue.\n#### 1,045"
        assert extract_answer(text_comma) == "1045"

    def test_noisy_outputs_and_fallback(self) -> None:
        noisy = (
            "Let's check: 12 + 8 = 20. Wait, we forgot 5! "
            "So 20 + 5 = 25. Therefore, the answer is 25 apples."
        )
        assert extract_answer(noisy) == "25"

        prose_only = "We multiply 3 by 7 and add 2 to get -19.5 at the end."
        assert extract_answer(prose_only) == "-19.5"

    def test_no_answer_returns_none(self) -> None:
        assert extract_answer("") is None
        assert extract_answer("I cannot solve this problem without more info.") is None
        assert extract_answer(r"Truncated output ending with \boxed{") is None
        assert extract_choice_answer(r"Truncated choice \boxed{") is None


class TestAnswersMatch:
    @pytest.mark.parametrize(
        ("pred", "gold", "expected"),
        [
            ("42", "42", True),
            ("1,200", "1200.00", True),
            (r"\frac{3}{4}", "0.75", True),
            ("1/3", r"\frac{2}{6}", True),
            ("-5.0", "-5", True),
            ("41", "42", False),
            (None, "42", False),
            ("42", None, False),
        ],
    )
    def test_equivalence(self, pred: str | None, gold: str | None, expected: bool) -> None:
        assert answers_match(pred, gold) is expected


class TestSymbolicAndMCQ:
    def test_symbolic_math_expressions(self) -> None:
        assert normalize_answer(r"2\sqrt{3}") == r"2\sqrt{3}"
        assert normalize_answer(r"\left( 3, \frac{\pi}{2} \right)") == r"(3,\frac{\pi}{2})"
        assert extract_answer(r"Therefore the point is \boxed{(3, \dfrac{\pi}{2})}.") == r"(3,\frac{\pi}{2})"
        assert answers_match(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \dfrac{\pi}{2})")

    def test_extract_choice_answer(self) -> None:
        assert extract_choice_answer(r"Reasoning... \boxed{D}") == "D"
        assert extract_choice_answer(r"Option \boxed{(G)} is right.") == "G"
        assert extract_choice_answer("The correct answer is **C**.") == "C"
        assert extract_choice_answer("The answer is a positive integer, so I choose B.") == "B"
        assert extract_choice_answer("No valid option mentioned.") is None
