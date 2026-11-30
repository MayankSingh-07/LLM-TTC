"""Deterministic benchmark dataset loaders backed by HuggingFace datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import load_dataset

from ttc.config import BenchmarkName, TaskType
from ttc.parser import extract_answer, normalize_answer


@dataclass(frozen=True)
class MathProblem:
    """Single benchmark problem with normalized ground-truth answer."""

    id: str
    question: str
    answer_text: str
    ground_truth: str
    task_type: TaskType = "math"
    metadata: Optional[dict[str, str]] = None


def _select_indices(total: int, num_problems: Optional[int], seed: int, shuffle: bool) -> list[int]:
    indices = list(range(total))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)
    return indices[:num_problems] if num_problems is not None else indices


def load_gsm8k_test(
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load the GSM8K test split deterministically with local HuggingFace caching."""
    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="test",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    selected_indices = _select_indices(len(dataset), num_problems, seed, shuffle)
    problems: list[MathProblem] = []
    for orig_idx in selected_indices:
        row = dataset[orig_idx]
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
                task_type="math",
            )
        )
    return problems


def load_math500_test(
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load the MATH-500 benchmark split deterministically."""
    dataset = load_dataset(
        "HuggingFaceH4/MATH-500",
        split="test",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    selected_indices = _select_indices(len(dataset), num_problems, seed, shuffle)
    problems: list[MathProblem] = []
    for orig_idx in selected_indices:
        row = dataset[orig_idx]
        raw_ans = str(row["answer"]).strip()
        gold = normalize_answer(raw_ans) or raw_ans
        problems.append(
            MathProblem(
                id=f"math500_test_{orig_idx}",
                question=str(row["problem"]).strip(),
                answer_text=str(row.get("solution", raw_ans)),
                ground_truth=gold,
                task_type="math",
                metadata={
                    "subject": str(row.get("subject", "")),
                    "level": str(row.get("level", "")),
                },
            )
        )
    return problems


def load_mmlu_pro_test(
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load the MMLU-Pro 10-choice multi-domain benchmark deterministically."""
    dataset = load_dataset(
        "TIGER-Lab/MMLU-Pro",
        split="test",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    selected_indices = _select_indices(len(dataset), num_problems, seed, shuffle)
    problems: list[MathProblem] = []
    for orig_idx in selected_indices:
        row = dataset[orig_idx]
        options = [str(opt).strip() for opt in row["options"]]
        letters = "ABCDEFGHIJ"
        formatted_opts = "\n".join(
            f"({letters[i]}) {opt}" for i, opt in enumerate(options) if i < len(letters)
        )
        question_text = (
            f"Category: {row.get('category', 'general')}\n\n"
            f"{str(row['question']).strip()}\n\n"
            f"Options:\n{formatted_opts}"
        )
        gold = str(row["answer"]).strip().upper()
        problems.append(
            MathProblem(
                id=f"mmlu_pro_test_{orig_idx}",
                question=question_text,
                answer_text=gold,
                ground_truth=gold,
                task_type="mcq",
                metadata={"category": str(row.get("category", ""))},
            )
        )
    return problems


def load_mmlu_test(
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load the MMLU (57-subject) 4-choice benchmark deterministically."""
    dataset = load_dataset(
        "cais/mmlu",
        "all",
        split="test",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    selected_indices = _select_indices(len(dataset), num_problems, seed, shuffle)
    letters = "ABCD"
    problems: list[MathProblem] = []
    for orig_idx in selected_indices:
        row = dataset[orig_idx]
        choices = [str(c).strip() for c in row["choices"]]
        formatted_opts = "\n".join(
            f"({letters[i]}) {opt}" for i, opt in enumerate(choices) if i < len(letters)
        )
        question_text = (
            f"Subject: {row.get('subject', 'general')}\n\n"
            f"{str(row['question']).strip()}\n\n"
            f"Options:\n{formatted_opts}"
        )
        ans_idx = int(row["answer"])
        gold = letters[ans_idx]
        problems.append(
            MathProblem(
                id=f"mmlu_test_{orig_idx}",
                question=question_text,
                answer_text=gold,
                ground_truth=gold,
                task_type="mcq",
                metadata={"subject": str(row.get("subject", ""))},
            )
        )
    return problems


def load_benchmark_dataset(
    benchmark: BenchmarkName | str,
    num_problems: Optional[int] = 100,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    shuffle: bool = True,
) -> list[MathProblem]:
    """Load a supported benchmark dataset by name."""
    name = benchmark.lower().strip()
    if name == "gsm8k":
        return load_gsm8k_test(num_problems=num_problems, seed=seed, cache_dir=cache_dir, shuffle=shuffle)
    if name == "math500":
        return load_math500_test(num_problems=num_problems, seed=seed, cache_dir=cache_dir, shuffle=shuffle)
    if name == "mmlu_pro":
        return load_mmlu_pro_test(num_problems=num_problems, seed=seed, cache_dir=cache_dir, shuffle=shuffle)
    if name == "mmlu":
        return load_mmlu_test(num_problems=num_problems, seed=seed, cache_dir=cache_dir, shuffle=shuffle)
    raise ValueError(f"Unsupported benchmark {benchmark!r}. Choose from: gsm8k, math500, mmlu_pro, mmlu.")
