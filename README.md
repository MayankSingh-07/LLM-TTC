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

### 4. Run 100-Problem Benchmarks (`gsm8k`, `math500`, `mmlu_pro`, `mmlu`)

```bash
# GSM8K (default)
ttc run --base-url http://localhost:8080/v1 --model Qwen2.5-3B-Instruct --num-problems 100 --max-concurrency 4

# General & Competition Benchmarks
ttc run --benchmark math500 --num-problems 100 --max-tokens 1536 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
ttc run --benchmark mmlu_pro --num-problems 100 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
ttc run --benchmark mmlu --num-problems 100 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
```

If interrupted, re-running the exact command resumes from the flushed `results/` JSONL checkpoints automatically (pass `--no-resume` to start fresh).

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

### 6. Solve a Single Prompt (`ttc solve`) vs. Side-by-Side Comparison (`ttc demo`)

Use `ttc solve` when you want **just the single best reasoning chain and final answer** using your chosen TTC strategy (`greedy`, `majority_vote`, `best_of_n`, `weighted_vote`, `self_verify`, `self_refine`):

```bash
# Majority Voting (N=8)
ttc solve "A train travels 60 mph for 2.5 hours, then 80 mph for 1.5 hours. Total distance?" --strategy majority_vote --n 8

# Verifier-Guided Best-of-N (N=4)
ttc solve "Solve 3x + 7 = 22 for x." --strategy best_of_n --n 4

# Sequential Self-Refine (K=3 rounds)
ttc solve "What is 17 * 24 - 18?" --strategy self_refine --k-rounds 3
```

Use `ttc demo` to compare `Greedy (N=1)` side-by-side against `Majority Vote` and `Self-Verify`:

```bash
ttc demo "A train travels 60 miles per hour for 2.5 hours, then 80 miles per hour for 1.5 hours. What is the total distance traveled?" \
  --base-url http://localhost:8080/v1 \
  --model Qwen2.5-3B-Instruct \
  --n 8
```

---

## Benchmark Results: Official Baseline vs. Local TTC Scaling

Evaluated on **4 standard benchmarks** (`100` deterministic test problems each, `seed=42`) using **`Qwen2.5-3B-Instruct` (`Q4_K_M`, 2.10 GB GGUF)** served locally via `llama-server` (`-ngl 99 -fa on -np 4 -c 16384`) on an NVIDIA RTX 4050 (6 GB VRAM), compared against the official published FP16 scores ([Qwen2.5 Blog](https://qwenlm.github.io/blog/qwen2.5/)).

### Cross-Benchmark Comparison (Official FP16 vs. Local Q4_K_M + TTC)

| Benchmark | Domain / Format | Official FP16 | Local `Q4_K_M` Greedy (N=1) | Local `Q4_K_M` + TTC (MV N=4) | Local `Q4_K_M` + TTC (MV N=8) | Best TTC Gain vs. Greedy | Best TTC vs. Official FP16 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K** | Grade-school math CoT | 86.70% | 81.00% | 84.00% | **90.00%** | **+9.00%** | **+3.30%** |
| **MATH-500** | Competition math (Symbolic/LaTeX) | **65.90%** | 51.00% | **60.00%** | 59.00% | **+9.00%** | -5.90% |
| **MMLU-Pro** | 10-choice multi-domain reasoning | 43.70% | 35.00% | **47.00%** | 44.00% | **+12.00%** | **+3.30%** |
| **MMLU** | 4-choice 57-subject general knowledge | 65.60%* | 62.00% | **67.00%** | 66.00% | **+5.00%** | **+1.40%** |

*\*Official MMLU reference shown is `Qwen2.5-3B` (65.60%; `Qwen2.5-3B-Instruct` `MMLU-redux` is 64.40%).*

![Official FP16 vs Local Q4_K_M + TTC Across Benchmarks](docs/plots/multi_benchmark_comparison.png)

> **Key Takeaways**:
> 1. **Consistent Gains Across All Domains**: TTC improves accuracy on every single benchmark (**+5.0% to +12.0%** over Greedy `N=1` on the exact same `Q4_K_M` model).
> 2. **Beating Official FP16 with a 4-Bit Local Model**: On **GSM8K (`90.0%` vs `86.7%`)**, **MMLU-Pro (`47.0%` vs `43.7%`)**, and **MMLU (`67.0%` vs `65.6%`)**, test-time scaling pushes the quantized 3B model *above* the unquantized FP16 baseline.
> 3. **Where Harder Benchmarks Saturate**: On **MATH-500**, TTC yields a strong `+9.0%` jump (`51.0% -> 60.0%`) before plateauing below `65.9%`, because Level 4–5 competition math errors are more strongly correlated across rollouts without an external symbolic/Python verifier.

### Detailed Token & Latency Breakdown (100 Problems per Benchmark)

#### 1. GSM8K (All 4 TTC Strategy Families)

| Strategy | Family | Budget (N / K) | Accuracy (%) | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency (s) | P95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_n1` | greedy | N=1 | 81.00% (81/100) | 110.4 | 340.6 | 451.0 | 4.03 | 5.78 |
| `majority_vote_n4` | majority_vote | N=4 | 84.00% (84/100) | 441.6 | 1371.3 | 1812.9 | 5.83 | 9.00 |
| `majority_vote_n8` | majority_vote | N=8 | **90.00%** (90/100) | 883.1 | 2703.5 | 3586.6 | 10.88 | 15.41 |
| `self_verify_weighted_n4` | self_verify | N=4 | 83.00% (83/100) | 2463.8 | 2566.6 | 5030.4 | 11.35 | 15.52 |
| `self_refine_k3` | self_refine | K=3 | 84.00% (84/100) | 1669.8 | 1324.7 | 2994.6 | 15.89 | 21.79 |

#### 2. MATH-500, MMLU-Pro, and MMLU

| Benchmark | Strategy | Accuracy (%) | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency (s) | P95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH-500** | `greedy_n1` | 51.00% (51/100) | 121.7 | 705.0 | 826.6 | 8.45 | 18.52 |
| **MATH-500** | `majority_vote_n4` | **60.00%** (60/100) | 486.7 | 2769.5 | 3256.2 | 12.90 | 22.45 |
| **MATH-500** | `majority_vote_n8` | 59.00% (59/100) | 973.4 | 5464.3 | 6437.7 | 23.71 | 42.53 |
| **MMLU-Pro** | `greedy_n1` | 35.00% (35/100) | 232.4 | 526.6 | 759.0 | 6.33 | 12.34 |
| **MMLU-Pro** | `majority_vote_n4` | **47.00%** (47/100) | 929.8 | 2090.6 | 3020.4 | 9.49 | 15.67 |
| **MMLU-Pro** | `majority_vote_n8` | 44.00% (44/100) | 1859.6 | 4155.7 | 6015.3 | 17.78 | 31.92 |
| **MMLU** | `greedy_n1` | 62.00% (62/100) | 174.9 | 327.4 | 502.4 | 3.91 | 6.02 |
| **MMLU** | `majority_vote_n4` | **67.00%** (67/100) | 699.6 | 1362.8 | 2062.5 | 6.05 | 8.50 |
| **MMLU** | `majority_vote_n8` | 66.00% (66/100) | 1399.3 | 2742.9 | 4142.1 | 11.45 | 16.13 |

### GSM8K Scaling & Pareto Plots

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
