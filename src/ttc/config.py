"""Configuration dataclasses for the TTC Inference Scaling Engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

StrategyType = Literal["greedy", "majority_vote", "self_verify", "self_refine"]
VerifyMode = Literal["best_of_n", "weighted"]
BenchmarkName = Literal["gsm8k", "math500", "mmlu_pro", "mmlu"]
TaskType = Literal["math", "mcq"]

DEFAULT_MATH_SYSTEM_PROMPT = (
    "You are a careful mathematical reasoning assistant. "
    "Solve the problem step by step, showing every intermediate calculation clearly. "
    "At the very end, put your final numerical answer inside \\boxed{}."
)

DEFAULT_MCQ_SYSTEM_PROMPT = (
    "You are a knowledgeable reasoning assistant. "
    "Analyze the problem step by step, eliminate incorrect choices, and at the very end "
    "put ONLY the single final option letter (e.g., A, B, C, ...) inside \\boxed{}."
)


@dataclass
class EndpointConfig:
    """OpenAI-compatible inference endpoint settings."""

    base_url: str = field(
        default_factory=lambda: (
            os.environ.get("TTC_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://localhost:8080/v1"
        )
    )
    api_key: str = field(
        default_factory=lambda: (
            os.environ.get("TTC_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "local-no-key-needed"
        )
    )
    timeout_sec: float = 120.0
    max_retries: int = 2
    max_concurrency: int = 2


@dataclass
class ModelConfig:
    """Model generation defaults."""

    model: str = field(
        default_factory=lambda: os.environ.get("TTC_MODEL", "Qwen2.5-1.5B-Instruct")
    )
    max_tokens: int = 1024
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT


@dataclass
class StrategyConfig:
    """Configuration for a single Test-Time Compute strategy run."""

    name: StrategyType
    n: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    k_rounds: int = 3
    verify_mode: VerifyMode = "weighted"
    verify_temperature: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"Budget n must be >= 1, got {self.n}")
        if self.k_rounds < 1:
            raise ValueError(f"k_rounds must be >= 1, got {self.k_rounds}")
        if not self.label:
            if self.name == "greedy":
                self.label = "greedy_n1"
            elif self.name == "majority_vote":
                self.label = f"majority_vote_n{self.n}"
            elif self.name == "self_verify":
                self.label = f"self_verify_{self.verify_mode}_n{self.n}"
            elif self.name == "self_refine":
                self.label = f"self_refine_k{self.k_rounds}"
            else:
                self.label = f"{self.name}_n{self.n}"


@dataclass
class BenchmarkConfig:
    """Top-level configuration for a benchmark sweep."""

    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    strategies: list[StrategyConfig] = field(default_factory=list)
    benchmark: BenchmarkName = "gsm8k"
    num_problems: int = 100
    seed: int = 42
    output_dir: Path = Path("results")
    dataset_cache_dir: Optional[Path] = None


def default_benchmark_strategies() -> list[StrategyConfig]:
    """Return the standard TTC scaling sweep across budgets N=1,4,8,16."""
    return [
        StrategyConfig(name="greedy", n=1, temperature=0.0, top_p=1.0),
        StrategyConfig(name="majority_vote", n=4, temperature=0.7, top_p=0.9),
        StrategyConfig(name="majority_vote", n=8, temperature=0.7, top_p=0.9),
        StrategyConfig(name="majority_vote", n=16, temperature=0.7, top_p=0.9),
        StrategyConfig(
            name="self_verify",
            n=4,
            temperature=0.7,
            top_p=0.9,
            verify_mode="weighted",
        ),
        StrategyConfig(
            name="self_verify",
            n=8,
            temperature=0.7,
            top_p=0.9,
            verify_mode="weighted",
        ),
        StrategyConfig(
            name="self_verify",
            n=16,
            temperature=0.7,
            top_p=0.9,
            verify_mode="weighted",
        ),
        StrategyConfig(
            name="self_refine",
            n=1,
            k_rounds=3,
            temperature=0.0,
            top_p=1.0,
        ),
    ]
