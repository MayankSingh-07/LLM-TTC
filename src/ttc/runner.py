"""Benchmark orchestrator with immediate JSONL checkpointing and resume."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from ttc.client import AsyncTTCClient, LLMClient
from ttc.config import (
    DEFAULT_MATH_SYSTEM_PROMPT,
    DEFAULT_MCQ_SYSTEM_PROMPT,
    BenchmarkConfig,
    StrategyConfig,
)
from ttc.dataset import MathProblem, load_benchmark_dataset
from ttc.parser import answers_match
from ttc.strategies import execute_strategy


@dataclass
class StrategySummary:
    """Aggregated evaluation metrics for a single strategy configuration."""

    strategy: str
    strategy_name: str
    n: int
    k_rounds: int
    verify_mode: str
    num_problems: int
    num_correct: int
    accuracy_pct: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    avg_latency_sec: float
    p50_latency_sec: float
    p95_latency_sec: float


def _load_existing_checkpoint(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read valid JSONL records from an existing checkpoint file."""
    if not jsonl_path.exists():
        return []

    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                # Ignore partially written trailing line from an interrupted run
                continue
    return records


def load_all_results(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load all strategy JSONL files from results_dir grouped by strategy label."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not results_dir.exists():
        return grouped

    for jsonl_path in sorted(results_dir.glob("*.jsonl")):
        records = _load_existing_checkpoint(jsonl_path)
        for rec in records:
            label = str(rec.get("strategy") or jsonl_path.stem)
            grouped.setdefault(label, []).append(rec)
    return grouped


def summarize_records(records: list[dict[str, Any]]) -> StrategySummary:
    """Compute accuracy, token, and latency statistics from per-problem records."""
    if not records:
        raise ValueError("Cannot summarize an empty list of records")

    first = records[0]
    num_problems = len(records)
    num_correct = sum(1 for r in records if bool(r.get("correct", False)))
    accuracy_pct = (num_correct / num_problems) * 100.0

    prompt_tokens = [float(r.get("prompt_tokens", 0)) for r in records]
    completion_tokens = [float(r.get("completion_tokens", 0)) for r in records]
    total_tokens = [float(r.get("total_tokens", 0)) for r in records]
    latencies = [float(r.get("latency_sec", 0.0)) for r in records]

    return StrategySummary(
        strategy=str(first.get("strategy", "unknown")),
        strategy_name=str(first.get("strategy_name", first.get("strategy", "unknown"))),
        n=int(first.get("n", 1)),
        k_rounds=int(first.get("k_rounds", 1)),
        verify_mode=str(first.get("verify_mode", "")),
        num_problems=num_problems,
        num_correct=num_correct,
        accuracy_pct=accuracy_pct,
        avg_prompt_tokens=float(np.mean(prompt_tokens)),
        avg_completion_tokens=float(np.mean(completion_tokens)),
        avg_total_tokens=float(np.mean(total_tokens)),
        avg_latency_sec=float(np.mean(latencies)),
        p50_latency_sec=float(np.percentile(latencies, 50)),
        p95_latency_sec=float(np.percentile(latencies, 95)),
    )


async def run_strategy_benchmark(
    client: LLMClient,
    problems: list[MathProblem],
    strategy_config: StrategyConfig,
    output_dir: Path,
    system_prompt: str,
    resume: bool = True,
    console: Optional[Console] = None,
) -> list[dict[str, Any]]:
    """Run a single strategy across problems with immediate JSONL checkpointing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{strategy_config.label}.jsonl"
    active_console = console or Console()

    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    existing_records = _load_existing_checkpoint(jsonl_path) if resume else []
    completed_ids = {str(r["problem_id"]) for r in existing_records if "problem_id" in r}
    records_by_id: dict[str, dict[str, Any]] = {
        str(r["problem_id"]): r for r in existing_records if "problem_id" in r
    }

    pending_problems = [p for p in problems if p.id not in completed_ids]

    if not pending_problems:
        active_console.print(
            f"[green]✓[/green] [bold]{strategy_config.label}[/bold]: "
            f"all {len(problems)} problems already checkpointed in {jsonl_path}"
        )
        return [records_by_id[p.id] for p in problems if p.id in records_by_id]

    mode = "a" if jsonl_path.exists() and resume else "w"
    correct_so_far = sum(
        1 for p in problems if p.id in records_by_id and bool(records_by_id[p.id].get("correct"))
    )
    done_so_far = len(problems) - len(pending_problems)

    with (
        jsonl_path.open(mode, encoding="utf-8") as fh,
        Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("[yellow]{task.fields[acc]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=active_console,
        ) as progress,
    ):
        acc_str = (
            f"acc: {(correct_so_far / done_so_far) * 100:.1f}%"
            if done_so_far > 0
            else "acc: --"
        )
        task_id = progress.add_task(
            strategy_config.label,
            total=len(problems),
            completed=done_so_far,
            acc=acc_str,
        )

        for problem in pending_problems:
            res = await execute_strategy(
                client=client,
                question=problem.question,
                config=strategy_config,
                system_prompt=system_prompt,
                task_type=problem.task_type,
            )
            if problem.task_type == "mcq":
                is_correct = (
                    res.predicted_answer is not None
                    and res.predicted_answer.strip().upper() == problem.ground_truth.strip().upper()
                )
            else:
                is_correct = answers_match(res.predicted_answer, problem.ground_truth)
            if is_correct:
                correct_so_far += 1
            done_so_far += 1

            record: dict[str, Any] = {
                "problem_id": problem.id,
                "question": problem.question,
                "strategy": strategy_config.label,
                "strategy_name": strategy_config.name,
                "n": strategy_config.n,
                "k_rounds": strategy_config.k_rounds,
                "verify_mode": strategy_config.verify_mode,
                "correct": is_correct,
                "predicted_answer": res.predicted_answer,
                "ground_truth": problem.ground_truth,
                "total_tokens": res.total_tokens,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_sec": round(res.latency_sec, 4),
                "raw_trajectories": res.raw_trajectories,
                "metadata": res.metadata,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            records_by_id[problem.id] = record

            progress.update(
                task_id,
                advance=1,
                acc=f"acc: {(correct_so_far / done_so_far) * 100:.1f}%",
            )

    return [records_by_id[p.id] for p in problems if p.id in records_by_id]


async def run_benchmark(
    config: BenchmarkConfig,
    resume: bool = True,
    console: Optional[Console] = None,
) -> list[StrategySummary]:
    """Run all configured TTC strategies on the selected benchmark and return summaries."""
    active_console = console or Console()
    active_console.print(
        f"[bold]Loading {config.benchmark.upper()} test split[/bold] "
        f"(num_problems={config.num_problems}, seed={config.seed})..."
    )
    problems = load_benchmark_dataset(
        benchmark=config.benchmark,
        num_problems=config.num_problems,
        seed=config.seed,
        cache_dir=config.dataset_cache_dir,
    )

    system_prompt = config.model.system_prompt
    if problems and problems[0].task_type == "mcq" and system_prompt == DEFAULT_MATH_SYSTEM_PROMPT:
        system_prompt = DEFAULT_MCQ_SYSTEM_PROMPT

    summaries: list[StrategySummary] = []
    async with AsyncTTCClient(config.endpoint, config.model) as client:
        for strategy_cfg in config.strategies:
            records = await run_strategy_benchmark(
                client=client,
                problems=problems,
                strategy_config=strategy_cfg,
                output_dir=config.output_dir,
                system_prompt=system_prompt,
                resume=resume,
                console=active_console,
            )
            if records:
                summaries.append(summarize_records(records))

    return summaries
