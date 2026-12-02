"""Core Test-Time Compute (TTC) inference scaling strategies."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

from ttc.client import GenerationResult, LLMClient
from ttc.config import DEFAULT_MATH_SYSTEM_PROMPT, StrategyConfig, TaskType
from ttc.parser import extract_answer, extract_choice_answer

_VERIFY_SCORE_PATTERNS = [
    re.compile(r"score\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?", re.IGNORECASE),
    re.compile(r"rating\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?", re.IGNORECASE),
    re.compile(r"\\boxed\{(\d+(?:\.\d+)?)\}"),
    re.compile(r"(\d+(?:\.\d+)?)\s*/\s*10"),
]


@dataclass
class StrategyResult:
    """Aggregated output, token usage, latency, and trajectories for one problem."""

    strategy: str
    predicted_answer: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    raw_trajectories: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_solve_messages(
    question: str,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Problem:\n{question}"},
    ]


def _build_verify_messages(question: str, candidate_solution: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a strict mathematical verifier. Inspect the candidate solution "
                "line by line for arithmetic errors, missing conditions, or flawed logic. "
                "Provide a brief critique, then output a confidence score from 0 to 10 "
                "(0 = completely wrong, 10 = fully verified and correct) in the exact "
                "format `Score: X/10`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Problem:\n{question}\n\n"
                f"Candidate Solution:\n{candidate_solution}\n\n"
                "Verify every step and end with `Score: X/10`."
            ),
        },
    ]


def _build_refine_messages(
    question: str,
    previous_solution: str,
    round_idx: int,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Problem:\n{question}"},
        {"role": "assistant", "content": previous_solution},
        {
            "role": "user",
            "content": (
                f"Refinement Round {round_idx}: Carefully review your previous solution "
                "for any arithmetic mistakes, sign errors, misread problem details, or "
                "logical leaps. Explicitly verify each calculation. If you find any issue "
                "or want to improve clarity, write a corrected step-by-step solution; "
                "otherwise confirm your derivation. End with your final numerical answer "
                "inside \\boxed{}."
            ),
        },
    ]


def parse_verifier_score(text: str, default: float = 5.0) -> float:
    """Extract a 0-10 verifier score from critique text, clamped to [0.0, 10.0]."""
    if not text or not text.strip():
        return default

    for pattern in _VERIFY_SCORE_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            try:
                val = float(matches[-1])
                return max(0.0, min(10.0, val))
            except ValueError:
                continue

    # Fallback: last standalone number in [0, 10]
    nums = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", text)
    for token in reversed(nums):
        try:
            val = float(token)
            if 0.0 <= val <= 10.0:
                return val
        except ValueError:
            continue

    return default


def _select_majority_answer(answers: list[Optional[str]]) -> tuple[Optional[str], dict[str, int]]:
    """Select the most frequent non-None answer with deterministic first-seen tie-breaking."""
    valid_answers = [ans for ans in answers if ans is not None]
    if not valid_answers:
        return None, {}

    counts = Counter(valid_answers)
    first_index: dict[str, int] = {}
    for idx, ans in enumerate(valid_answers):
        if ans not in first_index:
            first_index[ans] = idx

    best_answer = max(
        counts.keys(),
        key=lambda ans: (counts[ans], -first_index[ans]),
    )
    return best_answer, dict(counts)


def _aggregate_usage(results: list[GenerationResult]) -> tuple[int, int, int]:
    prompt_tokens = sum(r.prompt_tokens for r in results)
    completion_tokens = sum(r.completion_tokens for r in results)
    total_tokens = sum(r.total_tokens for r in results)
    return prompt_tokens, completion_tokens, total_tokens


def _extract_for_task(text: str, task_type: TaskType = "math") -> Optional[str]:
    if task_type == "mcq":
        return extract_choice_answer(text)
    return extract_answer(text)


async def run_greedy(
    client: LLMClient,
    question: str,
    config: StrategyConfig,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    task_type: TaskType = "math",
) -> StrategyResult:
    """Greedy baseline: N=1, temperature=0.0."""
    t0 = time.perf_counter()
    messages = _build_solve_messages(question, system_prompt)
    gen = await client.generate(
        messages=messages,
        temperature=0.0,
        top_p=1.0,
    )
    latency = time.perf_counter() - t0
    ans = _extract_for_task(gen.text, task_type)

    return StrategyResult(
        strategy=config.label,
        predicted_answer=ans,
        prompt_tokens=gen.prompt_tokens,
        completion_tokens=gen.completion_tokens,
        total_tokens=gen.total_tokens,
        latency_sec=latency,
        raw_trajectories=[
            {
                "role": "solver",
                "index": 0,
                "text": gen.text,
                "extracted_answer": ans,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "total_tokens": gen.total_tokens,
                "latency_sec": gen.latency_sec,
            }
        ],
        metadata={"candidate_answers": [ans]},
    )


async def run_majority_vote(
    client: LLMClient,
    question: str,
    config: StrategyConfig,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    task_type: TaskType = "math",
) -> StrategyResult:
    """Parallel Self-Consistency: sample N chains and take majority vote."""
    t0 = time.perf_counter()
    messages = _build_solve_messages(question, system_prompt)
    tasks = [
        client.generate(
            messages=messages,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        for _ in range(config.n)
    ]
    generations = await asyncio.gather(*tasks)
    latency = time.perf_counter() - t0

    trajectories: list[dict[str, Any]] = []
    answers: list[Optional[str]] = []
    for idx, gen in enumerate(generations):
        ans = _extract_for_task(gen.text, task_type)
        answers.append(ans)
        trajectories.append(
            {
                "role": "solver",
                "index": idx,
                "text": gen.text,
                "extracted_answer": ans,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "total_tokens": gen.total_tokens,
                "latency_sec": gen.latency_sec,
            }
        )

    winner, vote_counts = _select_majority_answer(answers)
    prompt_tokens, completion_tokens, total_tokens = _aggregate_usage(list(generations))

    return StrategyResult(
        strategy=config.label,
        predicted_answer=winner,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_sec=latency,
        raw_trajectories=trajectories,
        metadata={
            "n": config.n,
            "vote_counts": vote_counts,
            "candidate_answers": answers,
        },
    )


async def run_self_verify(
    client: LLMClient,
    question: str,
    config: StrategyConfig,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    task_type: TaskType = "math",
) -> StrategyResult:
    """Verifier-Guided Best-of-N or Weighted Majority Voting."""
    t0 = time.perf_counter()
    solve_messages = _build_solve_messages(question, system_prompt)
    solve_tasks = [
        client.generate(
            messages=solve_messages,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        for _ in range(config.n)
    ]
    solve_gens = list(await asyncio.gather(*solve_tasks))
    candidate_answers = [_extract_for_task(gen.text, task_type) for gen in solve_gens]

    # Verify each candidate that yielded a parseable answer
    verify_indices = [i for i, ans in enumerate(candidate_answers) if ans is not None]
    verify_tasks = [
        client.generate(
            messages=_build_verify_messages(question, solve_gens[i].text),
            temperature=config.verify_temperature,
            top_p=1.0,
            max_tokens=384,
        )
        for i in verify_indices
    ]
    verify_gens_list = list(await asyncio.gather(*verify_tasks)) if verify_tasks else []
    verify_map: dict[int, GenerationResult] = dict(zip(verify_indices, verify_gens_list))

    latency = time.perf_counter() - t0

    trajectories: list[dict[str, Any]] = []
    scores: list[float] = []
    for idx, gen in enumerate(solve_gens):
        ans = candidate_answers[idx]
        v_gen = verify_map.get(idx)
        score = parse_verifier_score(v_gen.text) if v_gen is not None else 0.0
        scores.append(score)

        trajectories.append(
            {
                "role": "solver_and_verifier",
                "index": idx,
                "text": gen.text,
                "extracted_answer": ans,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "total_tokens": gen.total_tokens,
                "latency_sec": gen.latency_sec,
                "verifier_score": score,
                "verifier_critique": v_gen.text if v_gen is not None else None,
                "verifier_prompt_tokens": v_gen.prompt_tokens if v_gen is not None else 0,
                "verifier_completion_tokens": v_gen.completion_tokens if v_gen is not None else 0,
            }
        )

    valid_indices = [i for i, ans in enumerate(candidate_answers) if ans is not None]
    vote_counts: dict[str, int] = dict(
        Counter(candidate_answers[i] for i in valid_indices if candidate_answers[i] is not None)
    )
    weighted_votes: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    for i in valid_indices:
        ans = candidate_answers[i]
        assert ans is not None
        weighted_votes[ans] += scores[i]
        if ans not in first_seen:
            first_seen[ans] = i

    predicted: Optional[str] = None
    if valid_indices:
        if config.verify_mode == "best_of_n":
            best_idx = max(
                valid_indices,
                key=lambda i: (
                    scores[i],
                    vote_counts.get(candidate_answers[i] or "", 0),
                    -i,
                ),
            )
            predicted = candidate_answers[best_idx]
        else:
            # Weighted Majority Voting: sum verifier weights per normalized answer
            predicted = max(
                weighted_votes.keys(),
                key=lambda ans: (
                    weighted_votes[ans],
                    vote_counts.get(ans, 0),
                    -first_seen[ans],
                ),
            )

    all_gens = solve_gens + verify_gens_list
    prompt_tokens, completion_tokens, total_tokens = _aggregate_usage(all_gens)

    return StrategyResult(
        strategy=config.label,
        predicted_answer=predicted,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_sec=latency,
        raw_trajectories=trajectories,
        metadata={
            "n": config.n,
            "verify_mode": config.verify_mode,
            "vote_counts": vote_counts,
            "weighted_votes": dict(weighted_votes),
            "candidate_answers": candidate_answers,
            "scores": scores,
        },
    )


async def run_self_refine(
    client: LLMClient,
    question: str,
    config: StrategyConfig,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    task_type: TaskType = "math",
) -> StrategyResult:
    """Sequential Scaling: initial solution followed by K critique-and-revise rounds."""
    t0 = time.perf_counter()
    all_gens: list[GenerationResult] = []
    trajectories: list[dict[str, Any]] = []
    round_answers: list[Optional[str]] = []

    # Round 0: initial generation
    initial_gen = await client.generate(
        messages=_build_solve_messages(question, system_prompt),
        temperature=config.temperature,
        top_p=config.top_p,
    )
    all_gens.append(initial_gen)
    current_text = initial_gen.text
    current_answer = _extract_for_task(current_text, task_type)
    round_answers.append(current_answer)
    trajectories.append(
        {
            "role": "initial",
            "round": 0,
            "text": current_text,
            "extracted_answer": current_answer,
            "prompt_tokens": initial_gen.prompt_tokens,
            "completion_tokens": initial_gen.completion_tokens,
            "total_tokens": initial_gen.total_tokens,
            "latency_sec": initial_gen.latency_sec,
        }
    )

    # Rounds 1..K: iterative self-critique & revision
    for round_idx in range(1, config.k_rounds + 1):
        refine_gen = await client.generate(
            messages=_build_refine_messages(
                question=question,
                previous_solution=current_text,
                round_idx=round_idx,
                system_prompt=system_prompt,
            ),
            temperature=config.temperature,
            top_p=config.top_p,
        )
        all_gens.append(refine_gen)
        revised_answer = _extract_for_task(refine_gen.text, task_type)
        round_answers.append(revised_answer)
        trajectories.append(
            {
                "role": "refine",
                "round": round_idx,
                "text": refine_gen.text,
                "extracted_answer": revised_answer,
                "prompt_tokens": refine_gen.prompt_tokens,
                "completion_tokens": refine_gen.completion_tokens,
                "total_tokens": refine_gen.total_tokens,
                "latency_sec": refine_gen.latency_sec,
            }
        )
        current_text = refine_gen.text
        if revised_answer is not None:
            current_answer = revised_answer

    latency = time.perf_counter() - t0
    prompt_tokens, completion_tokens, total_tokens = _aggregate_usage(all_gens)

    return StrategyResult(
        strategy=config.label,
        predicted_answer=current_answer,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_sec=latency,
        raw_trajectories=trajectories,
        metadata={
            "k_rounds": config.k_rounds,
            "round_answers": round_answers,
        },
    )


async def execute_strategy(
    client: LLMClient,
    question: str,
    config: StrategyConfig,
    system_prompt: str = DEFAULT_MATH_SYSTEM_PROMPT,
    task_type: TaskType = "math",
) -> StrategyResult:
    """Dispatch a StrategyConfig to its corresponding TTC implementation."""
    if config.name == "greedy":
        return await run_greedy(client, question, config, system_prompt, task_type=task_type)
    if config.name == "majority_vote":
        return await run_majority_vote(client, question, config, system_prompt, task_type=task_type)
    if config.name == "self_verify":
        return await run_self_verify(client, question, config, system_prompt, task_type=task_type)
    if config.name == "self_refine":
        return await run_self_refine(client, question, config, system_prompt, task_type=task_type)
    raise ValueError(f"Unsupported TTC strategy: {config.name!r}")


def select_best_trajectory(res: StrategyResult) -> Optional[dict[str, Any]]:
    """Pick the single best reasoning trajectory matching res.predicted_answer."""
    if not res.raw_trajectories:
        return None

    matching = [
        traj
        for traj in res.raw_trajectories
        if res.predicted_answer is not None and traj.get("extracted_answer") == res.predicted_answer
    ]
    pool = matching if matching else res.raw_trajectories

    # For sequential refinement, prefer the latest matching round
    if any("round" in t for t in pool):
        return max(pool, key=lambda t: int(t.get("round", 0)))

    # For verifier-guided strategies, pick highest verifier_score (tie-break earliest)
    if any("verifier_score" in t for t in pool):
        return max(
            pool,
            key=lambda t: (float(t.get("verifier_score", 0.0)), -int(t.get("index", 0))),
        )

    return pool[0]
