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

## Benchmark Results

Observed on **GSM8K test subset (`num_problems=5`, `seed=42`)** using **`Qwen2.5-3B-Instruct` (`Q4_K_M`, 2.10 GB GGUF)** served locally via `llama-server` (`-ngl 99 -np 2 -c 8192`) on an NVIDIA RTX 4050 (6 GB VRAM):

| Strategy | Family | Budget (N / K) | Accuracy (%) | Avg Completion Tokens | Avg Total Tokens | Avg Latency (s) | P95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_n1` | greedy | N=1 | 80.00% (4/5) | 305.4 | 412.4 | 3.61 | 4.55 |
| `majority_vote_n4` | majority_vote | N=4 | 80.00% (4/5) | 1302.8 | 1730.8 | 8.46 | 10.22 |
| `majority_vote_n8` | majority_vote | N=8 | 100.00% (5/5) | 2492.4 | 3348.4 | 15.87 | 18.23 |
| `majority_vote_n16` | majority_vote | N=16 | 80.00% (4/5) | 5001.6 | 6713.6 | 32.41 | 37.34 |
| `self_verify_weighted_n4` | self_verify | N=4 | 80.00% (4/5) | 2341.8 | 4594.8 | 15.71 | 17.12 |
| `self_verify_weighted_n8` | self_verify | N=8 | 100.00% (5/5) | 4738.8 | 9352.0 | 31.79 | 34.85 |
| `self_verify_weighted_n16` | self_verify | N=16 | 80.00% (4/5) | 9478.0 | 18615.2 | 63.81 | 67.84 |
| `self_refine_k3` | self_refine | K=3 | 80.00% (4/5) | 1197.0 | 2760.6 | 14.30 | 17.77 |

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
