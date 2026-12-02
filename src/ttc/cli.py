"""Typer + Rich CLI for running TTC benchmarks, plotting, and live demos."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.columns import Columns
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from ttc.client import AsyncTTCClient
from ttc.config import (
    DEFAULT_MATH_SYSTEM_PROMPT,
    DEFAULT_MCQ_SYSTEM_PROMPT,
    BenchmarkConfig,
    BenchmarkName,
    EndpointConfig,
    ModelConfig,
    StrategyConfig,
    TaskType,
    VerifyMode,
    default_benchmark_strategies,
)
from ttc.runner import StrategySummary, run_benchmark
from ttc.strategies import (
    StrategyResult,
    execute_strategy,
    run_greedy,
    run_majority_vote,
    run_self_verify,
    select_best_trajectory,
)
from ttc.visualize import generate_all_reports

app = typer.Typer(
    name="ttc",
    help="Test-Time Compute (TTC) Inference Scaling Engine for local OpenAI-compatible LLMs.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _parse_strategy_list(
    strategies: Optional[str],
    budgets: str,
    k_rounds: int,
    verify_mode: VerifyMode,
) -> list[StrategyConfig]:
    """Build StrategyConfig list from CLI flags."""
    if not strategies:
        return default_benchmark_strategies()

    requested = [s.strip().lower() for s in strategies.split(",") if s.strip()]
    parsed_budgets = [int(b.strip()) for b in budgets.split(",") if b.strip()]
    configs: list[StrategyConfig] = []

    for name in requested:
        if name == "greedy":
            configs.append(StrategyConfig(name="greedy", n=1, temperature=0.0, top_p=1.0))
        elif name == "majority_vote":
            for n in parsed_budgets:
                configs.append(
                    StrategyConfig(name="majority_vote", n=n, temperature=0.7, top_p=0.9)
                )
        elif name == "self_verify":
            for n in parsed_budgets:
                configs.append(
                    StrategyConfig(
                        name="self_verify",
                        n=n,
                        temperature=0.7,
                        top_p=0.9,
                        verify_mode=verify_mode,
                    )
                )
        elif name == "self_refine":
            configs.append(
                StrategyConfig(
                    name="self_refine",
                    n=1,
                    k_rounds=k_rounds,
                    temperature=0.0,
                    top_p=1.0,
                )
            )
        else:
            raise typer.BadParameter(
                f"Unknown strategy {name!r}. Choose from: greedy, majority_vote, self_verify, self_refine."
            )

    return configs


def _print_summary_table(summaries: list[StrategySummary]) -> None:
    table = Table(title="TTC Benchmark Summary", show_header=True, header_style="bold magenta")
    table.add_column("Strategy", style="cyan")
    table.add_column("Budget", justify="center")
    table.add_column("Accuracy", justify="right", style="green")
    table.add_column("Avg Comp Tokens", justify="right")
    table.add_column("Avg Total Tokens", justify="right")
    table.add_column("Avg Latency", justify="right")

    for s in summaries:
        budget = f"K={s.k_rounds}" if s.strategy_name == "self_refine" else f"N={s.n}"
        table.add_row(
            s.strategy,
            budget,
            f"{s.accuracy_pct:.2f}% ({s.num_correct}/{s.num_problems})",
            f"{s.avg_completion_tokens:.1f}",
            f"{s.avg_total_tokens:.1f}",
            f"{s.avg_latency_sec:.2f}s",
        )
    console.print(table)


@app.command()
def run(
    base_url: Optional[str] = typer.Option(
        None, "--base-url", envvar="TTC_BASE_URL", help="OpenAI-compatible endpoint URL."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="TTC_API_KEY", help="API key for endpoint."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", envvar="TTC_MODEL", help="Model name served by endpoint."
    ),
    benchmark: BenchmarkName = typer.Option(
        "gsm8k",
        "--benchmark",
        "-b",
        help="Benchmark dataset: gsm8k, math500, mmlu_pro, or mmlu.",
    ),
    num_problems: int = typer.Option(
        100, "--num-problems", "-n", min=1, help="Number of benchmark test problems."
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic sampling seed."),
    max_concurrency: int = typer.Option(
        2, "--max-concurrency", min=1, help="Max concurrent inference requests."
    ),
    max_tokens: int = typer.Option(
        1024, "--max-tokens", min=64, help="Max completion tokens per call."
    ),
    strategies: Optional[str] = typer.Option(
        None,
        "--strategies",
        help="Comma-separated strategies (greedy,majority_vote,self_verify,self_refine). Defaults to full sweep.",
    ),
    budgets: str = typer.Option(
        "4,8,16",
        "--budgets",
        help="Comma-separated sample budgets N for majority_vote/self_verify when --strategies is set.",
    ),
    k_rounds: int = typer.Option(
        3, "--k-rounds", min=1, help="Refinement rounds K for self_refine."
    ),
    verify_mode: VerifyMode = typer.Option(
        "weighted", "--verify-mode", help="Verification aggregation: weighted or best_of_n."
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory for JSONL checkpoints and plots (defaults to results/ for gsm8k or results/<benchmark>/).",
    ),
    resume: bool = typer.Option(
        True, "--resume/--no-resume", help="Resume from existing JSONL checkpoints."
    ),
    generate_plots: bool = typer.Option(
        True, "--plot/--no-plot", help="Generate matplotlib plots and summary.md after run."
    ),
) -> None:
    """Run the Test-Time Compute benchmark sweep."""
    endpoint = EndpointConfig(max_concurrency=max_concurrency)
    if base_url:
        endpoint.base_url = base_url
    if api_key:
        endpoint.api_key = api_key

    model_cfg = ModelConfig(max_tokens=max_tokens)
    if model:
        model_cfg.model = model

    resolved_output_dir = output_dir or (
        Path("results") if benchmark == "gsm8k" else Path("results") / benchmark
    )

    strategy_configs = _parse_strategy_list(strategies, budgets, k_rounds, verify_mode)
    bench_cfg = BenchmarkConfig(
        endpoint=endpoint,
        model=model_cfg,
        strategies=strategy_configs,
        benchmark=benchmark,
        num_problems=num_problems,
        seed=seed,
        output_dir=resolved_output_dir,
    )

    console.print(
        Panel.fit(
            f"[bold]Endpoint:[/bold] {endpoint.base_url}\n"
            f"[bold]Model:[/bold] {model_cfg.model}\n"
            f"[bold]Benchmark:[/bold] {benchmark.upper()} | "
            f"[bold]Problems:[/bold] {num_problems} (seed={seed}) | "
            f"[bold]Max Concurrency:[/bold] {max_concurrency}\n"
            f"[bold]Strategies:[/bold] {', '.join(s.label for s in strategy_configs)}",
            title="TTC Inference Scaling Engine",
            border_style="blue",
        )
    )

    summaries = asyncio.run(run_benchmark(bench_cfg, resume=resume, console=console))
    _print_summary_table(summaries)

    if generate_plots and summaries:
        plot_paths, summary_path = generate_all_reports(resolved_output_dir, summaries=summaries)
        console.print(
            f"[green]✓[/green] Generated {summary_path} and {len(plot_paths)} plots in {resolved_output_dir / 'plots'}"
        )


@app.command()
def plot(
    results_dir: Path = typer.Option(
        Path("results"), "--results-dir", "-r", help="Directory containing strategy JSONL files."
    ),
) -> None:
    """Generate plots and summary.md from existing JSONL benchmark results."""
    plot_paths, summary_path = generate_all_reports(results_dir)
    console.print(f"[green]✓[/green] Summary written to [bold]{summary_path}[/bold]")
    for p in plot_paths:
        console.print(f"[green]✓[/green] Plot saved to [bold]{p}[/bold]")


def _format_vote_distribution(res: StrategyResult, include_weights: bool = False) -> str:
    vote_counts: dict[str, int] = res.metadata.get("vote_counts", {})
    weighted_votes: dict[str, float] = res.metadata.get("weighted_votes", {})
    if not vote_counts:
        return "[dim]No valid numeric answers extracted[/dim]"

    total_votes = max(1, sum(vote_counts.values()))
    sorted_items = sorted(
        vote_counts.items(),
        key=lambda kv: (
            weighted_votes.get(kv[0], float(kv[1])) if include_weights else kv[1],
            kv[1],
        ),
        reverse=True,
    )

    lines: list[str] = []
    for ans, count in sorted_items:
        bar_len = max(1, int(round((count / total_votes) * 16)))
        bar = "█" * bar_len
        marker = " [bold green]◀ winner[/bold green]" if ans == res.predicted_answer else ""
        if include_weights and ans in weighted_votes:
            lines.append(
                f"[bold]{ans:>10}[/bold] | {bar:<16} {count}x (w={weighted_votes[ans]:.1f}){marker}"
            )
        else:
            lines.append(f"[bold]{ans:>10}[/bold] | {bar:<16} {count}/{total_votes}{marker}")
    return "\n".join(lines)


@app.command()
def demo(
    problem: str = typer.Argument(..., help="Math problem to solve live."),
    n: int = typer.Option(8, "--n", min=2, help="Sample budget N for Majority Vote & Self-Verify."),
    base_url: Optional[str] = typer.Option(
        None, "--base-url", envvar="TTC_BASE_URL", help="OpenAI-compatible endpoint URL."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="TTC_API_KEY", help="API key for endpoint."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", envvar="TTC_MODEL", help="Model name served by endpoint."
    ),
    max_concurrency: int = typer.Option(
        2, "--max-concurrency", min=1, help="Max concurrent inference requests."
    ),
    max_tokens: int = typer.Option(
        1024, "--max-tokens", min=64, help="Max completion tokens per call."
    ),
    verify_mode: VerifyMode = typer.Option(
        "weighted", "--verify-mode", help="Self-Verify aggregation: weighted or best_of_n."
    ),
) -> None:
    """Interactive live demo comparing Greedy (N=1), Majority Vote (N=8), and Self-Verify."""
    endpoint = EndpointConfig(max_concurrency=max_concurrency)
    if base_url:
        endpoint.base_url = base_url
    if api_key:
        endpoint.api_key = api_key

    model_cfg = ModelConfig(max_tokens=max_tokens)
    if model:
        model_cfg.model = model

    console.print(Panel(f"[bold]{problem}[/bold]", title="Input Problem", border_style="cyan"))

    async def _run_demo() -> tuple[StrategyResult, StrategyResult, StrategyResult]:
        async with AsyncTTCClient(endpoint, model_cfg) as client:
            greedy_cfg = StrategyConfig(name="greedy", n=1, temperature=0.0, top_p=1.0)
            mv_cfg = StrategyConfig(name="majority_vote", n=n, temperature=0.7, top_p=0.9)
            sv_cfg = StrategyConfig(
                name="self_verify",
                n=n,
                temperature=0.7,
                top_p=0.9,
                verify_mode=verify_mode,
            )

            with console.status("[bold cyan]Running Greedy (N=1)..."):
                greedy_res = await run_greedy(client, problem, greedy_cfg, model_cfg.system_prompt)
            console.print(
                f"[green]✓[/green] Greedy (N=1) -> [bold]{greedy_res.predicted_answer}[/bold] "
                f"({greedy_res.completion_tokens} tok, {greedy_res.latency_sec:.2f}s)"
            )

            with console.status(f"[bold blue]Running Majority Vote (N={n})..."):
                mv_res = await run_majority_vote(client, problem, mv_cfg, model_cfg.system_prompt)
            console.print(
                f"[green]✓[/green] Majority Vote (N={n}) -> [bold]{mv_res.predicted_answer}[/bold] "
                f"({mv_res.completion_tokens} tok, {mv_res.latency_sec:.2f}s)"
            )

            with console.status(f"[bold green]Running Self-Verify (N={n}, {verify_mode})..."):
                sv_res = await run_self_verify(client, problem, sv_cfg, model_cfg.system_prompt)
            console.print(
                f"[green]✓[/green] Self-Verify (N={n}) -> [bold]{sv_res.predicted_answer}[/bold] "
                f"({sv_res.completion_tokens} tok, {sv_res.latency_sec:.2f}s)"
            )

            return greedy_res, mv_res, sv_res

    greedy_res, mv_res, sv_res = asyncio.run(_run_demo())

    base_tokens = max(1, greedy_res.total_tokens)
    comparison = Table(title="Side-by-Side Strategy Comparison", header_style="bold magenta")
    comparison.add_column("Strategy", style="cyan")
    comparison.add_column("Final Answer", style="bold green", justify="center")
    comparison.add_column("Completion Tokens", justify="right")
    comparison.add_column("Total Tokens", justify="right")
    comparison.add_column("Token Overhead", justify="right")
    comparison.add_column("Latency", justify="right")

    for label, res in [
        ("Greedy (N=1)", greedy_res),
        (f"Majority Vote (N={n})", mv_res),
        (f"Self-Verify (N={n}, {verify_mode})", sv_res),
    ]:
        overhead = res.total_tokens / base_tokens
        comparison.add_row(
            label,
            str(res.predicted_answer or "N/A"),
            str(res.completion_tokens),
            str(res.total_tokens),
            f"{overhead:.1f}x",
            f"{res.latency_sec:.2f}s",
        )

    console.print()
    console.print(comparison)
    console.print()

    panels = [
        Panel(
            f"[bold]Answer:[/bold] {greedy_res.predicted_answer or 'N/A'}\n\n"
            f"[dim]{(greedy_res.raw_trajectories[0]['text'][:320] + '...') if len(greedy_res.raw_trajectories[0]['text']) > 320 else greedy_res.raw_trajectories[0]['text']}[/dim]",
            title="Greedy (N=1)",
            border_style="white",
        ),
        Panel(
            _format_vote_distribution(mv_res, include_weights=False),
            title=f"Majority Vote Distribution (N={n})",
            border_style="blue",
        ),
        Panel(
            _format_vote_distribution(sv_res, include_weights=True),
            title=f"Self-Verify Weighted Votes (N={n})",
            border_style="green",
        ),
    ]
    console.print(Columns(panels, equal=True, expand=True))


def _resolve_solve_strategy(
    strategy: str,
    n: int,
    k_rounds: int,
    verify_mode: VerifyMode,
    temperature: Optional[float],
    top_p: Optional[float],
) -> StrategyConfig:
    """Resolve user-friendly strategy names (including best_of_n/weighted_vote) to StrategyConfig."""
    key = strategy.strip().lower().replace("-", "_")
    if key == "greedy":
        return StrategyConfig(
            name="greedy",
            n=1,
            temperature=0.0 if temperature is None else temperature,
            top_p=1.0 if top_p is None else top_p,
        )
    if key in {"majority_vote", "majority", "mv"}:
        return StrategyConfig(
            name="majority_vote",
            n=n,
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
        )
    if key in {"best_of_n", "bon"}:
        return StrategyConfig(
            name="self_verify",
            n=n,
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
            verify_mode="best_of_n",
        )
    if key in {"weighted_vote", "weighted", "self_verify"}:
        resolved_mode: VerifyMode = "weighted" if key in {"weighted_vote", "weighted"} else verify_mode
        return StrategyConfig(
            name="self_verify",
            n=n,
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
            verify_mode=resolved_mode,
        )
    if key in {"self_refine", "refine"}:
        return StrategyConfig(
            name="self_refine",
            n=1,
            k_rounds=k_rounds,
            temperature=0.0 if temperature is None else temperature,
            top_p=1.0 if top_p is None else top_p,
        )
    raise typer.BadParameter(
        f"Unknown strategy {strategy!r}. Choose from: greedy, majority_vote, best_of_n, weighted_vote, self_verify, self_refine."
    )


@app.command()
def solve(
    problem: str = typer.Argument(..., help="Prompt or problem to solve using TTC."),
    strategy: str = typer.Option(
        "majority_vote",
        "--strategy",
        "-s",
        help="Strategy: greedy, majority_vote, best_of_n, weighted_vote, self_verify, or self_refine.",
    ),
    n: int = typer.Option(
        8, "--n", min=1, help="Sample budget N for majority_vote, best_of_n, and self_verify."
    ),
    k_rounds: int = typer.Option(
        3, "--k-rounds", "-k", min=1, help="Critique-and-revise rounds K for self_refine."
    ),
    verify_mode: VerifyMode = typer.Option(
        "weighted",
        "--verify-mode",
        help="Aggregation mode when --strategy self_verify is used: weighted or best_of_n.",
    ),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", "-t", help="Override sampling temperature."
    ),
    top_p: Optional[float] = typer.Option(
        None, "--top-p", help="Override nucleus sampling top_p."
    ),
    task_type: TaskType = typer.Option(
        "math", "--task-type", help="Answer parser mode: math or mcq."
    ),
    base_url: Optional[str] = typer.Option(
        None, "--base-url", envvar="TTC_BASE_URL", help="OpenAI-compatible endpoint URL."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="TTC_API_KEY", help="API key for endpoint."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", envvar="TTC_MODEL", help="Model name served by endpoint."
    ),
    max_concurrency: int = typer.Option(
        2, "--max-concurrency", min=1, help="Max concurrent inference requests."
    ),
    max_tokens: int = typer.Option(
        1024, "--max-tokens", min=64, help="Max completion tokens per call."
    ),
    show_votes: bool = typer.Option(
        False, "--show-votes/--no-show-votes", help="Also print the candidate vote/score breakdown."
    ),
) -> None:
    """Solve a single prompt using a chosen TTC strategy and return the single best answer."""
    endpoint = EndpointConfig(max_concurrency=max_concurrency)
    if base_url:
        endpoint.base_url = base_url
    if api_key:
        endpoint.api_key = api_key

    system_prompt = DEFAULT_MCQ_SYSTEM_PROMPT if task_type == "mcq" else DEFAULT_MATH_SYSTEM_PROMPT
    model_cfg = ModelConfig(max_tokens=max_tokens, system_prompt=system_prompt)
    if model:
        model_cfg.model = model

    strategy_cfg = _resolve_solve_strategy(
        strategy=strategy,
        n=n,
        k_rounds=k_rounds,
        verify_mode=verify_mode,
        temperature=temperature,
        top_p=top_p,
    )

    async def _run_solve() -> StrategyResult:
        async with AsyncTTCClient(endpoint, model_cfg) as client:
            with console.status(f"[bold cyan]Solving with {strategy_cfg.label}..."):
                return await execute_strategy(
                    client=client,
                    question=problem,
                    config=strategy_cfg,
                    system_prompt=model_cfg.system_prompt,
                    task_type=task_type,
                )

    res = asyncio.run(_run_solve())
    best = select_best_trajectory(res)

    if best and best.get("text"):
        console.print(
            Panel(
                Markdown(str(best["text"])),
                title=f"Solution ({strategy_cfg.label})",
                border_style="cyan",
            )
        )

    vote_counts: dict[str, int] = res.metadata.get("vote_counts", {})
    ans = res.predicted_answer
    confidence_parts: list[str] = []
    if ans and ans in vote_counts:
        total_valid = sum(vote_counts.values())
        confidence_parts.append(f"Votes: {vote_counts[ans]}/{total_valid}")
    if best and "verifier_score" in best:
        confidence_parts.append(f"Verifier Score: {float(best['verifier_score']):.1f}/10")
    if strategy_cfg.name == "self_refine":
        confidence_parts.append(f"Rounds: {strategy_cfg.k_rounds}")

    confidence_str = f" | {' | '.join(confidence_parts)}" if confidence_parts else ""
    console.print(
        Panel.fit(
            f"[bold green]Final Answer:[/bold green] [bold]{ans or 'N/A'}[/bold]\n"
            f"[dim]Strategy: {strategy_cfg.label}{confidence_str} | "
            f"Tokens: {res.total_tokens} ({res.completion_tokens} completion) | "
            f"Latency: {res.latency_sec:.2f}s[/dim]",
            border_style="green",
        )
    )

    if show_votes and vote_counts:
        include_weights = strategy_cfg.name == "self_verify"
        console.print(
            Panel(
                _format_vote_distribution(res, include_weights=include_weights),
                title=f"Candidate Breakdown ({strategy_cfg.label})",
                border_style="blue",
            )
        )
