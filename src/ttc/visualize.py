"""Publication-quality matplotlib visualizations and Markdown summary generator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ttc.runner import StrategySummary, load_all_results, summarize_records

_PALETTE = {
    "greedy": "#4B5563",
    "majority_vote": "#2563EB",
    "self_verify": "#059669",
    "self_refine": "#D97706",
}

_DISPLAY_NAMES = {
    "greedy": "Greedy (N=1)",
    "majority_vote": "Majority Vote (Self-Consistency)",
    "self_verify": "Self-Verify (Verifier-Guided)",
    "self_refine": "Self-Refine (Sequential)",
}

_MARKERS = {
    "greedy": "s",
    "majority_vote": "o",
    "self_verify": "^",
    "self_refine": "D",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
        }
    )


def _short_label(summary: StrategySummary) -> str:
    if summary.strategy_name == "greedy":
        return "Greedy"
    if summary.strategy_name == "majority_vote":
        return f"MV (N={summary.n})"
    if summary.strategy_name == "self_verify":
        mode_tag = "BoN" if summary.verify_mode == "best_of_n" else "W-MV"
        return f"Verify-{mode_tag} (N={summary.n})"
    if summary.strategy_name == "self_refine":
        return f"Refine (K={summary.k_rounds})"
    return summary.strategy


def _compute_pareto_frontier(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return non-dominated (tokens, accuracy) points minimizing tokens & maximizing accuracy."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_acc = -1.0
    for tokens, acc in sorted_pts:
        if acc > best_acc:
            frontier.append((tokens, acc))
            best_acc = acc
    return frontier


def plot_accuracy_vs_budget(
    summaries: list[StrategySummary],
    output_path: Path,
) -> Path:
    """Plot Accuracy (%) vs. Compute Budget (N = 1, 4, 8, 16) across strategies."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)

    by_family: dict[str, list[StrategySummary]] = {}
    for s in summaries:
        by_family.setdefault(s.strategy_name, []).append(s)

    budgets = sorted({s.n for s in summaries if s.strategy_name in {"greedy", "majority_vote", "self_verify"}} | {1, 4, 8, 16})

    # Plot parallel strategies as curves over N
    for family in ("majority_vote", "self_verify"):
        items = sorted(by_family.get(family, []), key=lambda s: s.n)
        if not items:
            continue
        xs = [s.n for s in items]
        ys = [s.accuracy_pct for s in items]
        # Anchor at Greedy N=1 if available for visual continuity
        greedy_items = by_family.get("greedy", [])
        if greedy_items and 1 not in xs:
            xs = [1] + xs
            ys = [greedy_items[0].accuracy_pct] + ys

        is_mv = family == "majority_vote"
        ax.plot(
            xs,
            ys,
            marker=_MARKERS[family],
            color=_PALETTE[family],
            linewidth=2.8 if is_mv else 2.0,
            linestyle="-" if is_mv else "-.",
            markersize=8.5 if is_mv else 7.0,
            zorder=3 if is_mv else 4,
            label=_DISPLAY_NAMES[family],
        )
        for s in items:
            offset = (-12, 8) if is_mv else (12, -13)
            ax.annotate(
                f"{s.accuracy_pct:.1f}%",
                (s.n, s.accuracy_pct),
                textcoords="offset points",
                xytext=offset,
                ha="center",
                fontsize=8.3,
                color=_PALETTE[family],
                fontweight="bold",
            )

    # Plot Greedy baseline
    if "greedy" in by_family:
        g = by_family["greedy"][0]
        ax.axhline(
            g.accuracy_pct,
            color=_PALETTE["greedy"],
            linestyle="--",
            linewidth=1.5,
            label=f"Greedy Baseline ({g.accuracy_pct:.1f}%)",
        )
        ax.scatter(
            [1],
            [g.accuracy_pct],
            color=_PALETTE["greedy"],
            marker=_MARKERS["greedy"],
            s=70,
            zorder=5,
        )

    # Plot Self-Refine at effective call budget (1 + K) or reference line
    if "self_refine" in by_family:
        for sr in sorted(by_family["self_refine"], key=lambda s: s.k_rounds):
            eff_n = 1 + sr.k_rounds
            ax.scatter(
                [eff_n],
                [sr.accuracy_pct],
                color=_PALETTE["self_refine"],
                marker=_MARKERS["self_refine"],
                s=90,
                zorder=6,
                label=f"Self-Refine (K={sr.k_rounds}, {eff_n} calls)",
            )
            ax.annotate(
                f"{sr.accuracy_pct:.1f}%",
                (eff_n, sr.accuracy_pct),
                textcoords="offset points",
                xytext=(16, 7),
                ha="left",
                fontsize=8.3,
                color=_PALETTE["self_refine"],
                fontweight="bold",
            )

    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Compute Budget (N Samples / Equivalent Calls)")
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_title("Test-Time Compute Scaling: Accuracy vs. Compute Budget")
    ax.set_ylim(0, min(105, max((s.accuracy_pct for s in summaries), default=80) + 15))
    ax.legend(loc="lower right", fontsize=8.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_accuracy_vs_tokens(
    summaries: list[StrategySummary],
    output_path: Path,
) -> Path:
    """Plot Pareto frontier of Accuracy (%) vs. Avg Completion Tokens (log scale)."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)

    points: list[tuple[float, float]] = []
    plotted_families: set[str] = set()

    for s in summaries:
        tokens = max(1.0, s.avg_completion_tokens)
        acc = s.accuracy_pct
        points.append((tokens, acc))
        color = _PALETTE.get(s.strategy_name, "#6B7280")
        marker = _MARKERS.get(s.strategy_name, "o")
        label = (
            _DISPLAY_NAMES.get(s.strategy_name, s.strategy_name)
            if s.strategy_name not in plotted_families
            else None
        )
        plotted_families.add(s.strategy_name)

        ax.scatter(
            tokens,
            acc,
            color=color,
            marker=marker,
            s=85,
            zorder=5,
            label=label,
            edgecolors="white",
            linewidth=0.8,
        )
        offset_map = {
            "greedy": (6, 7),
            "majority_vote": (6, 7),
            "self_verify": (6, -13),
            "self_refine": (-6, -14),
        }
        xytext = offset_map.get(s.strategy_name, (6, 5))
        ha = "right" if s.strategy_name == "self_refine" else "left"
        ax.annotate(
            _short_label(s),
            (tokens, acc),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            fontsize=8.3,
            color="#111827",
        )

    frontier = _compute_pareto_frontier(points)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(
            fx,
            fy,
            color="#DC2626",
            linestyle="-.",
            linewidth=1.6,
            alpha=0.85,
            label="Pareto Frontier",
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Average Completion Tokens per Problem (log scale)")
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_title("Compute-Optimal Pareto Frontier: Accuracy vs. Completion Tokens")
    ax.set_ylim(0, min(105, max((s.accuracy_pct for s in summaries), default=80) + 15))
    ax.legend(loc="lower right", fontsize=8.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_strategy_comparison(
    summaries: list[StrategySummary],
    output_path: Path,
) -> Path:
    """Plot side-by-side bar chart comparing strategies on Accuracy and Latency."""
    _configure_style()

    # Select one representative run per strategy family (highest accuracy, then largest N)
    family_order = ["greedy", "majority_vote", "self_verify", "self_refine"]
    selected: list[StrategySummary] = []
    for family in family_order:
        candidates = [s for s in summaries if s.strategy_name == family]
        if candidates:
            best = max(candidates, key=lambda s: (s.accuracy_pct, s.n, s.k_rounds))
            selected.append(best)

    if not selected:
        selected = summaries

    labels = [_short_label(s) for s in selected]
    accs = [s.accuracy_pct for s in selected]
    latencies = [s.avg_latency_sec for s in selected]
    colors = [_PALETTE.get(s.strategy_name, "#6B7280") for s in selected]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)
    x = np.arange(len(selected))
    bar_width = 0.56

    bars1 = ax1.bar(x, accs, width=bar_width, color=colors, edgecolor="#1F2937", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy Comparison")
    ax1.set_ylim(0, min(108, max(accs, default=80) + 15))
    for bar, val in zip(bars1, accs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    bars2 = ax2.bar(x, latencies, width=bar_width, color=colors, edgecolor="#1F2937", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=12, ha="right")
    ax2.set_ylabel("Mean Latency per Problem (s)")
    ax2.set_title("Latency Comparison")
    ax2.set_ylim(0, max(latencies, default=5.0) * 1.22 + 0.1)
    for bar, val in zip(bars2, latencies):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(latencies, default=1.0) * 0.025,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(
        "TTC Strategy Comparison: Accuracy vs. Wall-Clock Latency",
        fontsize=12.5,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_multi_benchmark_comparison(
    rows: list[dict[str, float | str]],
    output_path: Path,
) -> Path:
    """Plot grouped bar chart comparing Official FP16, Local Greedy, and TTC across benchmarks.

    Each item in `rows` should contain:
      - `benchmark`: display name (e.g. "GSM8K", "MATH-500", "MMLU-Pro", "MMLU")
      - `official`: official published FP16 accuracy (%)
      - `greedy`: local Q4_K_M greedy (N=1) accuracy (%)
      - `ttc_n4`: local Q4_K_M majority_vote_n4 accuracy (%)
      - `ttc_n8`: local Q4_K_M majority_vote_n8 accuracy (%)
    """
    _configure_style()
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)

    benchmarks = [str(r["benchmark"]) for r in rows]
    official = [float(r["official"]) for r in rows]
    greedy = [float(r["greedy"]) for r in rows]
    ttc_n4 = [float(r["ttc_n4"]) for r in rows]
    ttc_n8 = [float(r["ttc_n8"]) for r in rows]

    x = np.arange(len(benchmarks))
    width = 0.19

    series = [
        ("Official FP16 (Published)", official, "#6B7280", -1.5 * width),
        ("Local Q4_K_M Greedy (N=1)", greedy, "#9CA3AF", -0.5 * width),
        ("Local Q4_K_M + TTC (MV N=4)", ttc_n4, "#2563EB", 0.5 * width),
        ("Local Q4_K_M + TTC (MV N=8)", ttc_n8, "#059669", 1.5 * width),
    ]

    for label, vals, color, offset in series:
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.55,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#111827",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 106)
    ax.set_title("Qwen2.5-3B-Instruct: Official FP16 vs. Local Q4_K_M + TTC Across Benchmarks")
    ax.legend(loc="upper right", fontsize=8.8, ncol=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def write_summary_markdown(
    summaries: list[StrategySummary],
    output_path: Path,
) -> Path:
    """Write a clean Markdown table summarizing all benchmarked strategies."""
    ordered = sorted(
        summaries,
        key=lambda s: (
            {"greedy": 0, "majority_vote": 1, "self_verify": 2, "self_refine": 3}.get(
                s.strategy_name, 9
            ),
            s.n,
            s.k_rounds,
        ),
    )

    lines = [
        "# Test-Time Compute (TTC) Benchmark Summary",
        "",
        "| Strategy | Family | Budget (N / K) | Problems | Correct | Accuracy (%) | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency (s) | P95 Latency (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in ordered:
        budget = f"K={s.k_rounds}" if s.strategy_name == "self_refine" else f"N={s.n}"
        lines.append(
            f"| `{s.strategy}` | {s.strategy_name} | {budget} | "
            f"{s.num_problems} | {s.num_correct} | {s.accuracy_pct:.2f}% | "
            f"{s.avg_prompt_tokens:.1f} | {s.avg_completion_tokens:.1f} | "
            f"{s.avg_total_tokens:.1f} | {s.avg_latency_sec:.2f} | {s.p95_latency_sec:.2f} |"
        )
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def generate_all_reports(
    results_dir: Path,
    summaries: Optional[list[StrategySummary]] = None,
) -> tuple[list[Path], Path]:
    """Generate the 3 benchmark plots in results/plots/ and results/summary.md."""
    if summaries is None:
        grouped = load_all_results(results_dir)
        summaries = [summarize_records(recs) for recs in grouped.values() if recs]

    if not summaries:
        raise ValueError(f"No benchmark JSONL results found in {results_dir}")

    plots_dir = results_dir / "plots"
    plot_paths = [
        plot_accuracy_vs_budget(summaries, plots_dir / "accuracy_vs_budget.png"),
        plot_accuracy_vs_tokens(summaries, plots_dir / "accuracy_vs_tokens.png"),
        plot_strategy_comparison(summaries, plots_dir / "strategy_comparison.png"),
    ]
    summary_path = write_summary_markdown(summaries, results_dir / "summary.md")
    return plot_paths, summary_path
