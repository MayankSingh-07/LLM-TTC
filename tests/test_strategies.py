"""Unit tests for TTC strategies and checkpointing using a mocked async client."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from ttc.client import GenerationResult
from ttc.config import StrategyConfig
from ttc.dataset import MathProblem
from ttc.runner import run_strategy_benchmark
from ttc.strategies import (
    parse_verifier_score,
    run_greedy,
    run_majority_vote,
    run_self_refine,
    run_self_verify,
    select_best_trajectory,
)
from ttc.visualize import generate_all_reports


class MockAsyncClient:
    """Deterministic async mock implementing the LLMClient protocol."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
    ) -> GenerationResult:
        idx = len(self.calls)
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
        )
        text = self._responses[idx] if idx < len(self._responses) else self._responses[-1]
        return GenerationResult(
            text=text,
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            latency_sec=0.01,
            finish_reason="stop",
        )


def test_greedy_strategy() -> None:
    client = MockAsyncClient([r"2 + 2 = 4. \boxed{4}"])
    cfg = StrategyConfig(name="greedy", n=1, temperature=0.0, top_p=1.0)
    res = asyncio.run(run_greedy(client, "What is 2 + 2?", cfg))

    assert res.predicted_answer == "4"
    assert res.total_tokens == 140
    assert len(client.calls) == 1
    assert client.calls[0]["temperature"] == 0.0
    assert len(res.raw_trajectories) == 1


def test_majority_vote_selects_plurality_and_ignores_unparseable() -> None:
    responses = [
        r"Wrong path: \boxed{99}",
        r"Good path: \boxed{42}",
        "Oops, I got confused and gave no number.",
        r"Another good path: \boxed{42.0}",
        r"Third good path: \boxed{42}",
    ]
    client = MockAsyncClient(responses)
    cfg = StrategyConfig(name="majority_vote", n=5, temperature=0.7, top_p=0.9)
    res = asyncio.run(run_majority_vote(client, "Solve problem", cfg))

    assert res.predicted_answer == "42"
    assert res.metadata["vote_counts"] == {"99": 1, "42": 3}
    assert res.total_tokens == 5 * 140
    assert len(client.calls) == 5
    assert all(c["temperature"] == 0.7 for c in client.calls)


def test_majority_vote_tie_breaking_deterministic() -> None:
    # 10 appears twice, 20 appears twice; 10 appears earlier -> 10 wins
    responses = [
        r"\boxed{10}",
        r"\boxed{20}",
        r"\boxed{20}",
        r"\boxed{10}",
    ]
    client = MockAsyncClient(responses)
    cfg = StrategyConfig(name="majority_vote", n=4, temperature=0.7, top_p=0.9)
    res = asyncio.run(run_majority_vote(client, "Tie problem", cfg))

    assert res.predicted_answer == "10"


def test_self_verify_weighted_majority_vs_best_of_n() -> None:
    # 4 candidates: "99" appears twice with low verifier scores (2, 2 => sum 4),
    # while "42" appears twice with high verifier scores (9, 8 => sum 17).
    solver_responses = [
        r"Guess A: \boxed{99}",
        r"Guess B: \boxed{42}",
        r"Guess C: \boxed{99}",
        r"Guess D: \boxed{42}",
    ]
    verify_responses = [
        "Arithmetic error in step 2. Score: 2/10",
        "All steps verified cleanly. Score: 9/10",
        "Logic is wrong. Score: 2/10",
        "Checked and valid. Score: 8/10",
    ]
    client = MockAsyncClient(solver_responses + verify_responses)
    cfg_weighted = StrategyConfig(
        name="self_verify",
        n=4,
        temperature=0.7,
        top_p=0.9,
        verify_mode="weighted",
    )
    res_weighted = asyncio.run(run_self_verify(client, "Problem", cfg_weighted))

    assert res_weighted.predicted_answer == "42"
    assert res_weighted.metadata["weighted_votes"]["42"] == 17.0
    assert res_weighted.metadata["weighted_votes"]["99"] == 4.0
    assert len(client.calls) == 8  # 4 solves + 4 verifications

    # Test Best-of-N where minority answer "77" has score 9.5 beating "10" (twice with score 3 each)
    bon_responses = [
        r"\boxed{10}",
        r"\boxed{10}",
        r"\boxed{77}",
        "Flawed. Score: 3/10",
        "Flawed. Score: 3/10",
        "Completely verified. Score: 9.5/10",
    ]
    bon_client = MockAsyncClient(bon_responses)
    cfg_bon = StrategyConfig(
        name="self_verify",
        n=3,
        temperature=0.7,
        top_p=0.9,
        verify_mode="best_of_n",
    )
    res_bon = asyncio.run(run_self_verify(bon_client, "Problem", cfg_bon))
    assert res_bon.predicted_answer == "77"


def test_self_refine_sequential_rounds() -> None:
    responses = [
        r"Initial mistake: 6 * 7 = 41. \boxed{41}",
        r"Critique: 6 * 7 is 42, not 41. Revised: \boxed{42}",
        r"Critique: Verified 6 * 7 = 42. Confirmed: \boxed{42}",
    ]
    client = MockAsyncClient(responses)
    cfg = StrategyConfig(name="self_refine", n=1, k_rounds=2, temperature=0.0, top_p=1.0)
    res = asyncio.run(run_self_refine(client, "What is 6 * 7?", cfg))

    assert res.predicted_answer == "42"
    assert len(client.calls) == 3  # initial + 2 refinement rounds
    assert res.metadata["round_answers"] == ["41", "42", "42"]
    assert res.total_tokens == 3 * 140
    # Verify round 1 saw the initial assistant message
    round1_messages = client.calls[1]["messages"]
    assert isinstance(round1_messages, list)
    assert any(
        m.get("role") == "assistant" and "41" in m.get("content", "")
        for m in round1_messages
    )


def test_parse_verifier_score_edge_cases() -> None:
    assert parse_verifier_score("Great work. Score: 8.5/10") == 8.5
    assert parse_verifier_score(r"Confidence \boxed{12}") == 10.0
    assert parse_verifier_score("No numeric rating provided") == 5.0


def test_runner_checkpoint_and_resume(tmp_path: Path) -> None:
    problems = [
        MathProblem(id="p1", question="1+1?", answer_text="#### 2", ground_truth="2"),
        MathProblem(id="p2", question="2+2?", answer_text="#### 4", ground_truth="4"),
        MathProblem(id="p3", question="3+3?", answer_text="#### 6", ground_truth="6"),
    ]
    cfg = StrategyConfig(name="greedy", n=1, temperature=0.0, top_p=1.0)

    # Simulate partial run: write checkpoint for p1 manually
    ckpt_path = tmp_path / f"{cfg.label}.jsonl"
    ckpt_path.write_text(
        json.dumps(
            {
                "problem_id": "p1",
                "question": "1+1?",
                "strategy": cfg.label,
                "strategy_name": "greedy",
                "n": 1,
                "k_rounds": 3,
                "verify_mode": "weighted",
                "correct": True,
                "predicted_answer": "2",
                "ground_truth": "2",
                "total_tokens": 100,
                "prompt_tokens": 70,
                "completion_tokens": 30,
                "latency_sec": 0.5,
                "raw_trajectories": [],
                "metadata": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Resume should only call client for p2 and p3 (2 calls total)
    client = MockAsyncClient([r"\boxed{4}", r"\boxed{99}"])
    records = asyncio.run(
        run_strategy_benchmark(
            client=client,
            problems=problems,
            strategy_config=cfg,
            output_dir=tmp_path,
            system_prompt="Solve.",
            resume=True,
        )
    )

    assert len(client.calls) == 2
    assert len(records) == 3
    assert [r["correct"] for r in records] == [True, True, False]


def test_visualize_generates_plots_and_summary(tmp_path: Path) -> None:
    sample_records = {
        "greedy_n1.jsonl": {
            "problem_id": "p1",
            "strategy": "greedy_n1",
            "strategy_name": "greedy",
            "n": 1,
            "k_rounds": 3,
            "verify_mode": "weighted",
            "correct": True,
            "prompt_tokens": 80,
            "completion_tokens": 120,
            "total_tokens": 200,
            "latency_sec": 1.2,
        },
        "majority_vote_n4.jsonl": {
            "problem_id": "p1",
            "strategy": "majority_vote_n4",
            "strategy_name": "majority_vote",
            "n": 4,
            "k_rounds": 3,
            "verify_mode": "weighted",
            "correct": True,
            "prompt_tokens": 320,
            "completion_tokens": 480,
            "total_tokens": 800,
            "latency_sec": 2.4,
        },
        "self_verify_weighted_n4.jsonl": {
            "problem_id": "p1",
            "strategy": "self_verify_weighted_n4",
            "strategy_name": "self_verify",
            "n": 4,
            "k_rounds": 3,
            "verify_mode": "weighted",
            "correct": True,
            "prompt_tokens": 600,
            "completion_tokens": 700,
            "total_tokens": 1300,
            "latency_sec": 3.5,
        },
        "self_refine_k3.jsonl": {
            "problem_id": "p1",
            "strategy": "self_refine_k3",
            "strategy_name": "self_refine",
            "n": 1,
            "k_rounds": 3,
            "verify_mode": "weighted",
            "correct": False,
            "prompt_tokens": 450,
            "completion_tokens": 400,
            "total_tokens": 850,
            "latency_sec": 3.0,
        },
    }
    for fname, rec in sample_records.items():
        (tmp_path / fname).write_text(json.dumps(rec) + "\n", encoding="utf-8")

    plot_paths, summary_path = generate_all_reports(tmp_path)
    assert summary_path.exists()
    assert len(plot_paths) == 3
    for p in plot_paths:
        assert p.exists() and p.stat().st_size > 0


def test_select_best_trajectory_and_solve_cli(monkeypatch: object) -> None:
    from typer.testing import CliRunner

    import ttc.cli as cli_mod

    # 1. Verifier-guided picks highest-scoring matching trajectory
    sv_client = MockAsyncClient(
        [
            r"Path A: \boxed{42}",
            r"Path B: \boxed{42}",
            "Okay. Score: 6/10",
            "Clean proof. Score: 9.5/10",
        ]
    )
    sv_cfg = StrategyConfig(name="self_verify", n=2, temperature=0.7, top_p=0.9, verify_mode="weighted")
    sv_res = asyncio.run(run_self_verify(sv_client, "Problem?", sv_cfg))
    best = select_best_trajectory(sv_res)
    assert best is not None
    assert best["index"] == 1
    assert best["verifier_score"] == 9.5

    # 2. Sequential refine picks final matching round
    sr_client = MockAsyncClient([r"\boxed{41}", r"\boxed{42}", r"\boxed{42}"])
    sr_cfg = StrategyConfig(name="self_refine", n=1, k_rounds=2, temperature=0.0, top_p=1.0)
    sr_res = asyncio.run(run_self_refine(sr_client, "6*7?", sr_cfg))
    best_sr = select_best_trajectory(sr_res)
    assert best_sr is not None
    assert best_sr["round"] == 2

    # 3. CLI strategy resolution & solve command via mocked AsyncTTCClient
    assert cli_mod._resolve_solve_strategy("best_of_n", 4, 3, "weighted", None, None).verify_mode == "best_of_n"
    assert cli_mod._resolve_solve_strategy("majority_vote", 8, 3, "weighted", None, None).n == 8
    assert cli_mod._resolve_solve_strategy("self_refine", 1, 2, "weighted", None, None).k_rounds == 2

    class _FakeClientCtx(MockAsyncClient):
        def __init__(self, endpoint: object, model_cfg: object) -> None:
            super().__init__([r"Step 1: 60*2.5=150, 80*1.5=120. Total = \boxed{270}"])

        async def __aenter__(self) -> "_FakeClientCtx":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(cli_mod, "AsyncTTCClient", _FakeClientCtx)  # type: ignore[attr-defined]
    runner = CliRunner()
    result = runner.invoke(
        cli_mod.app,
        ["solve", "Train distance?", "--strategy", "best_of_n", "--n", "2"],
    )
    assert result.exit_code == 0
    assert "Final Answer:" in result.output
    assert "270" in result.output

