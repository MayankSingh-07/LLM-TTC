# Test-Time Compute (TTC) Inference Scaling Engine

A production-grade Python engine for benchmarking and visualizing **test-time compute scaling** on local OpenAI-compatible LLM endpoints (`llama-server`, Ollama, vLLM) under tight consumer GPU constraints (6 GB VRAM + 24 GB RAM).

---

## Architecture

```mermaid
flowchart LR
    DS["GSM8K Loader (HuggingFace datasets)"] --> OR["Benchmark Runner (JSONL Checkpoint + Resume)"]
    OR --> ST["TTC Strategy Router"]
    ST --> G["Greedy Baseline (N=1, T=0.0)"]
    ST --> MV["Majority Vote (N=4,8,16, T=0.7)"]
    ST --> SV["Self-Verify (Best-of-N / Weighted Vote)"]
    ST --> SR["Self-Refine (Sequential K Rounds)"]
    G & MV & SV & SR --> CL["AsyncTTCClient (Semaphore Max Concurrency=2)"]
    CL --> EP["Local OpenAI-Compatible Endpoint (llama-server :8080)"]
    EP --> CL
    CL --> PA["Math Parser (boxed, ####, LaTeX Fractions)"]
    PA --> OR
    OR --> VIZ["Visualizer (300 DPI Matplotlib Plots + summary.md)"]
```

### Key Design Choices
- **Bounded Async Concurrency**: `AsyncTTCClient` enforces a per-loop `asyncio.Semaphore` (`max_concurrency=2` default) so parallel sampling ($N \in \{4, 8, 16\}$) maximizes KV-cache batching without OOMing 6 GB VRAM.
- **Immediate JSONL Checkpointing & Resume**: Every evaluated problem and its raw reasoning trajectories are flushed and `fsync`ed to `results/<strategy>.jsonl` immediately. Interrupted sweeps resume seamlessly from the last completed problem ID.
- **Robust Mathematical Equivalence**: `parser.py` extracts answers from nested `\boxed{...}`, GSM8K `####` markers, or final-answer prose, normalizing commas, currency, signs, decimals, and LaTeX fractions via exact `Fraction`/`Decimal` arithmetic.

---

## Repository Structure

```text
ttc/
├── pyproject.toml
├── README.md
├── src/ttc/
│   ├── __init__.py
│   ├── config.py          # Endpoint, model, and strategy dataclasses
│   ├── client.py          # Async OpenAI-compatible client with token & latency tracking
│   ├── parser.py          # Robust answer extraction & Fraction/Decimal normalization
│   ├── strategies.py      # greedy, majority_vote, self_verify, self_refine
│   ├── dataset.py         # Deterministic GSM8K test split loader
│   ├── runner.py          # Benchmark orchestrator with JSONL checkpointing & Rich progress
│   ├── visualize.py       # 300-DPI plots (plots/*.png) + summary.md exporter
│   └── cli.py             # Typer/Rich CLI (run, plot, demo)
├── tests/
│   ├── test_parser.py
│   └── test_strategies.py
└── results/               # Git-ignored raw JSONL trajectories, summary.md, and plots/
```

---

## Quickstart

### 1. Install Dependencies

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

### 2. Start Local `llama-server` (6 GB VRAM)

Start `llama-server` with `Qwen2.5-3B-Instruct` (`Q4_K_M`, ~2.1 GB weights) offloaded to GPU and 2 parallel KV-cache slots (`-np 2 -c 8192`) matching `max_concurrency=2`:

```bash
llama-server \
  -m ~/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  --alias Qwen2.5-3B-Instruct \
  -ngl 99 \
  -np 2 \
  -c 8192 \
  --host 127.0.0.1 \
  --port 8080
```

### 3. Run a 5-Problem Smoke Test

```bash
ttc run \
  --base-url http://localhost:8080/v1 \
  --model Qwen2.5-3B-Instruct \
  --num-problems 5 \
  --max-concurrency 2 \
  --strategies greedy,majority_vote,self_verify,self_refine \
  --budgets 4
```

### 4. Run the Full 100-Problem GSM8K Benchmark

```bash
ttc run \
  --base-url http://localhost:8080/v1 \
  --model Qwen2.5-3B-Instruct \
  --num-problems 100 \
  --max-concurrency 2
```

If interrupted, re-running the exact command resumes from the flushed `results/*.jsonl` checkpoints automatically (pass `--no-resume` to start fresh).

### 5. Generate Plots & Markdown Summary

Plots are generated automatically at the end of `ttc run`, or can be regenerated anytime from `results/*.jsonl`:

```bash
ttc plot --results-dir results
```

Outputs:
- `results/plots/accuracy_vs_budget.png`
- `results/plots/accuracy_vs_tokens.png`
- `results/plots/strategy_comparison.png`
- `results/summary.md`

### 6. Live Side-by-Side Demo

```bash
ttc demo "A train travels 60 miles per hour for 2.5 hours, then 80 miles per hour for 1.5 hours. What is the total distance traveled?" \
  --base-url http://localhost:8080/v1 \
  --model Qwen2.5-3B-Instruct \
  --n 8
```

---

## Benchmark Results: Official Baseline vs. Local TTC Scaling

Evaluated on the **GSM8K test split** (`openai/gsm8k`, `num_problems=100`, `seed=42`) using **`Qwen2.5-3B-Instruct` (`Q4_K_M`, 2.10 GB GGUF)** served locally via `llama-server` (`-ngl 99 -fa on -np 4 -c 16384`) on an NVIDIA RTX 4050 (6 GB VRAM), compared against the official published `Qwen2.5-3B-Instruct` FP16 score ([Qwen2.5 Blog](https://qwenlm.github.io/blog/qwen2.5/)).

### Official vs. TTC Comparison

| Model / Configuration | Eval Protocol | Problems | Accuracy (%) | Delta vs. Local Greedy | Delta vs. Official FP16 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Official `Qwen2.5-3B-Instruct` (FP16)** | 4-shot CoT (published) | 1,319 | **86.70%** | — | baseline |
| Local `Q4_K_M` — `greedy_n1` | Zero-shot CoT, N=1 | 100 | 81.00% (81/100) | baseline | -5.70% |
| Local `Q4_K_M` — `self_verify_weighted_n4` | Zero-shot CoT, N=4 + verify | 100 | 83.00% (83/100) | +2.00% | -3.70% |
| Local `Q4_K_M` — `majority_vote_n4` | Zero-shot CoT, N=4 | 100 | 84.00% (84/100) | +3.00% | -2.70% |
| Local `Q4_K_M` — `self_refine_k3` | Zero-shot CoT, K=3 rounds | 100 | 84.00% (84/100) | +3.00% | -2.70% |
| **Local `Q4_K_M` — `majority_vote_n8`** | Zero-shot CoT, N=8 | 100 | **90.00%** (90/100) | **+9.00%** | **+3.30%** |

> **Key Takeaway**: 4-bit quantization (`Q4_K_M`) + zero-shot prompting starts `5.7` points below the official FP16 4-shot baseline (`81.00%` vs `86.70%`). Scaling test-time compute recovers that gap completely and reaches **`90.00%`** with `majority_vote_n8` (`+9.00%` over local greedy, `+3.30%` over official FP16).

### Detailed Token & Latency Breakdown (100 Problems)

| Strategy | Family | Budget (N / K) | Accuracy (%) | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency (s) | P95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_n1` | greedy | N=1 | 81.00% (81/100) | 110.4 | 340.6 | 451.0 | 4.03 | 5.78 |
| `majority_vote_n4` | majority_vote | N=4 | 84.00% (84/100) | 441.6 | 1371.3 | 1812.9 | 5.83 | 9.00 |
| `majority_vote_n8` | majority_vote | N=8 | 90.00% (90/100) | 883.1 | 2703.5 | 3586.6 | 10.88 | 15.41 |
| `self_verify_weighted_n4` | self_verify | N=4 | 83.00% (83/100) | 2463.8 | 2566.6 | 5030.4 | 11.35 | 15.52 |
| `self_refine_k3` | self_refine | K=3 | 84.00% (84/100) | 1669.8 | 1324.7 | 2994.6 | 15.89 | 21.79 |

### Scaling & Pareto Plots

![Accuracy vs Compute Budget](docs/plots/accuracy_vs_budget.png)

![Accuracy vs Completion Tokens Pareto Frontier](docs/plots/accuracy_vs_tokens.png)

![TTC Strategy Comparison](docs/plots/strategy_comparison.png)

---

## Failure Modes & Scaling Bottlenecks

1. **Correlated Errors in Majority Voting**: Sampling at $T=0.7$ assumes reasoning errors are independent across rollouts. When a compact model (1.5B–3B) holds a systematic misconception (e.g., misreading a multi-step rate conversion or percentage base), multiple independent chains converge on the *same* wrong answer, causing majority vote to amplify confident errors.
2. **Self-Verification Bias (Sycophancy / Calibration Drift)**: Using the same small base model as both generator and verifier (`self_verify`) often exhibits leniency bias—plausible-looking arithmetic receives scores of 8–10/10 even when an intermediate sign or unit error invalidates the conclusion. In `best_of_n` mode, a single hallucinated 10/10 score can override a correct plurality; `weighted` mode mitigates this by combining verifier confidence with consensus frequency.
3. **Self-Refine Drift**: Without external ground-truth feedback (like a Python REPL or symbolic checker), `self_refine` on small models can second-guess an initially correct solution and introduce a new mistake during later revision rounds.
4. **Truncation & KV-Cache Thrashing**: Exceeding `max_tokens` during verbose chains leaves `\boxed{}` missing, forcing fallback parsing or `None` extraction. Keeping `max_concurrency=2` and matching `llama-server -np 2` prevents context-slot eviction and OOM on 6 GB VRAM.

---

## Development & Testing

```bash
pytest -v
```
