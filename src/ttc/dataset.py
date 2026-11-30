"""Deterministic GSM8K test-set loader backed by HuggingFace datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import load_dataset

from ttc.parser import extract_answer


@dataclass(frozen=True)
class MathProblem:
    """Single benchmark problem with extracted ground-truth answer."""

    id: str
    question: str
    answer_text: str
    ground_truth: str


def load_gsm8k_test(
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load the GSM8K test split deterministically with local HuggingFace caching.

    Args:
        num_problems: Maximum number of problems to return (None returns all).
        seed: Random seed used when shuffling for deterministic subset selection.
        cache_dir: Optional local directory for HuggingFace dataset cache.
        shuffle: Whether to deterministically shuffle before slicing.

    Returns:
        List of MathProblem items with normalized ground_truth answers.
    """
    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="test",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    indices = list(range(len(dataset)))
    if shuffle:
        import random

        rng = random.Random(seed)
        rng.shuffle(indices)
        selected_indices = indices[:num_problems] if num_problems is not None else indices
        rows = [dataset[i] for i in selected_indices]
    else:
        selected_indices = indices[:num_problems] if num_problems is not None else indices
        rows = [dataset[i] for i in selected_indices]

    problems: list[MathProblem] = []
    for orig_idx, row in zip(selected_indices, rows):
        answer_text = str(row["answer"])
        gold = extract_answer(answer_text)
        if gold is None:
            raise ValueError(
                f"Failed to parse ground-truth answer for GSM8K test index {orig_idx}: {answer_text!r}"
            )
        problems.append(
            MathProblem(
                id=f"gsm8k_test_{orig_idx}",
                question=str(row["question"]).strip(),
                answer_text=answer_text,
                ground_truth=gold,
            )
        )

    return problems
