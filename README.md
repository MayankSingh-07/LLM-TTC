# LLM-TTC: Test-Time Compute Scaling Engine

A Python tool to test and run **Test-Time Compute (TTC)** on small local LLMs (`Qwen2.5-3B-Instruct`) over an OpenAI-compatible server like `llama-server` or Ollama.

The idea is simple: instead of asking a small model once (`greedy`), spend a bit more inference time—generate multiple answers and vote, score them with a verification pass, or let the model critique and fix its own steps—and see how much accuracy improves on a **6 GB VRAM laptop GPU**.

---

## How It Works

```mermaid
flowchart LR
    DS["Dataset Loader (GSM8K / MATH-500 / MMLU-Pro / MMLU)"] --> OR["Runner (JSONL Checkpoint + Resume)"]
    OR --> ST["TTC Strategy"]
    ST --> G["Greedy (1 run, T=0.0)"]
    ST --> MV["Majority Vote (N runs, T=0.7)"]
    ST --> SV["Self-Verify (Best-of-N / Weighted Vote)"]
    ST --> SR["Self-Refine (K fix rounds)"]
    G & MV & SV & SR --> CL["Async Client (Semaphore limit 2-4)"]
    CL --> EP["Local llama-server (:8080)"]
    EP --> CL
    CL --> PA["Answer Parser (boxed, ####, fractions, A-J)"]
    PA --> OR
    OR --> VIZ["Plots + summary.md"]
```

### Main Design Decisions
- **Concurrency limit (`asyncio.Semaphore`)**: When running `N=8` or `N=16` samples, firing all requests at once can run a 6 GB GPU out of memory (OOM) or stall parallel slots. The client limits active requests (`max_concurrency=2` default, `4` with `-np 4`) to match what the GPU can hold.
- **Save after every problem (JSONL + resume)**: Long benchmarks can take 10–30+ minutes. Each problem and its raw model outputs are flushed to `results/<strategy>.jsonl` right away, so stopping and re-running picks up where it left off.
- **Consistent answer parsing**: Models write `0.75`, `\frac{3}{4}`, `$0.750`, or `x = 3/4`. `parser.py` normalizes numbers, fractions, and multiple-choice letters (`A`–`J`) *before* counting votes so equivalent answers vote together.

---

## Project Layout

```text
ttc/
├── pyproject.toml
├── README.md
├── docs/plots/            # Tracked comparison charts
├── src/ttc/
│   ├── __init__.py
│   ├── config.py          # Endpoint, model, and strategy settings
│   ├── client.py          # Async OpenAI client tracking tokens, latency, and concurrency
│   ├── parser.py          # Extracts & normalizes \boxed{}, ####, fractions, and MCQ letters
│   ├── strategies.py      # greedy, majority_vote, self_verify (best_of_n/weighted), self_refine
│   ├── dataset.py         # Loads GSM8K, MATH-500, MMLU-Pro, and MMLU from HuggingFace
│   ├── runner.py          # Runs benchmarks, saves JSONL checkpoints, resumes partial runs
│   ├── visualize.py       # Generates matplotlib charts and summary.md
│   └── cli.py             # CLI commands: run, plot, demo, solve
├── tests/
│   ├── test_parser.py
│   └── test_strategies.py
└── results/               # Git-ignored raw JSONL logs & local plots
```

---

## Setup & Usage

### 1. Install

```bash
uv venv --python 3.11
source .venv/bin/activate   # use activate.fish if you use fish shell
uv pip install -e .
```

### 2. Start `llama-server` (6 GB VRAM)

Load `Qwen2.5-3B-Instruct` (`Q4_K_M`, ~2.1 GB) on GPU with 4 parallel slots (`4096` context per slot, ~2.6 GB VRAM total):

```bash
~/.local/bin/llama-server \
  -m ~/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  --alias Qwen2.5-3B-Instruct \
  -ngl 99 -fa on -np 4 -c 16384 \
  --host 127.0.0.1 --port 8080
```

### 3. Run a Quick 5-Problem Test

```bash
ttc run \
  --base-url http://localhost:8080/v1 \
  --model Qwen2.5-3B-Instruct \
  --num-problems 5 \
  --max-concurrency 4 \
  --strategies greedy,majority_vote,self_verify,self_refine \
  --budgets 4
```

### 4. Run 100-Problem Benchmarks

```bash
# GSM8K (default)
ttc run --base-url http://localhost:8080/v1 --model Qwen2.5-3B-Instruct --num-problems 100 --max-concurrency 4

# Other benchmarks
ttc run --benchmark math500 --num-problems 100 --max-tokens 1536 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
ttc run --benchmark mmlu_pro --num-problems 100 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
ttc run --benchmark mmlu --num-problems 100 --max-concurrency 4 --strategies greedy,majority_vote --budgets 4,8
```

If a run gets stopped halfway, run the same command again to resume from `results/*.jsonl` (or pass `--no-resume` to start over).

### 5. Regenerate Charts & Table

```bash
ttc plot --results-dir results
```

### 6. Solve a Prompt (`ttc solve`) or Compare Live (`ttc demo`)

Use `ttc solve` when you just want **one best answer and explanation** using whichever strategy you choose:

```bash
# Majority Voting (N=8)
ttc solve "A train travels 60 mph for 2.5 hours, then 80 mph for 1.5 hours. Total distance?" --strategy majority_vote --n 8

# Verifier Best-of-N (N=4)
ttc solve "Solve 3x + 7 = 22 for x." --strategy best_of_n --n 4

# Sequential Self-Refine (K=3 rounds)
ttc solve "What is 17 * 24 - 18?" --strategy self_refine --k-rounds 3
```

Use `ttc demo` to compare `Greedy`, `Majority Vote`, and `Self-Verify` side-by-side:

```bash
ttc demo "A train travels 60 miles per hour for 2.5 hours, then 80 miles per hour for 1.5 hours. What is the total distance traveled?" --base-url http://localhost:8080/v1 --model Qwen2.5-3B-Instruct --n 4
```

---

## Benchmark Results

Tested on **100 problems per benchmark** (`seed=42`) using **`Qwen2.5-3B-Instruct` (`Q4_K_M`)** on an RTX 4050 Laptop GPU (6 GB VRAM), compared against the official FP16 numbers from the [Qwen2.5 Blog](https://qwenlm.github.io/blog/qwen2.5/).

### Official FP16 vs. Local 4-bit + TTC

| Benchmark | What It Tests | Official FP16 | Local `Q4_K_M` Greedy (N=1) | Local + TTC (MV N=4) | Local + TTC (MV N=8) | Best Gain vs. Greedy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GSM8K** | Grade-school math word problems | 86.70% | 81.00% | 84.00% | **90.00%** | **+9.00%** |
| **MATH-500** | High-school competition math | **65.90%** | 51.00% | **60.00%** | 59.00% | **+9.00%** |
| **MMLU-Pro** | 10-choice college/pro reasoning | 43.70% | 35.00% | **47.00%** | 44.00% | **+12.00%** |
| **MMLU** | 4-choice general knowledge (57 subjects) | 65.60%* | 62.00% | **67.00%** | 66.00% | **+5.00%** |

*\*Official MMLU figure is `Qwen2.5-3B` (65.60%; `Qwen2.5-3B-Instruct` `MMLU-redux` is 64.40%).*

![Official FP16 vs Local Q4_K_M + TTC Across Benchmarks](docs/plots/multi_benchmark_comparison.png)

### What We Observed
- **TTC helped on every benchmark (+5% to +12%)**: Even on a 4-bit 3B model, voting across multiple samples beat single-pass greedy decoding across math, general knowledge, and 10-option reasoning.
- **Recovered the quantization drop**: On GSM8K (`90.0%` vs `86.7%`), MMLU-Pro (`47.0%` vs `43.7%`), and MMLU (`67.0%` vs `65.6%`), TTC pushed the 4-bit local model past the official FP16 baseline.
- **Harder math still hits a ceiling**: On MATH-500, TTC improved `51% -> 60%`, then leveled off below `65.9%` because if a 3B model doesn't know the math trick for a hard problem, multiple samples fail the same way.

### Token & Latency Numbers (100 Problems Each)

#### GSM8K (All 4 Strategies)

| Strategy | Budget | Accuracy | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_n1` | N=1 | 81.00% (81/100) | 110.4 | 340.6 | 451.0 | 4.03s | 5.78s |
| `majority_vote_n4` | N=4 | 84.00% (84/100) | 441.6 | 1371.3 | 1812.9 | 5.83s | 9.00s |
| `majority_vote_n8` | N=8 | **90.00%** (90/100) | 883.1 | 2703.5 | 3586.6 | 10.88s | 15.41s |
| `self_verify_weighted_n4` | N=4 | 83.00% (83/100) | 2463.8 | 2566.6 | 5030.4 | 11.35s | 15.52s |
| `self_refine_k3` | K=3 | 84.00% (84/100) | 1669.8 | 1324.7 | 2994.6 | 15.89s | 21.79s |

#### MATH-500, MMLU-Pro, and MMLU

| Benchmark | Strategy | Accuracy | Avg Prompt Tokens | Avg Completion Tokens | Avg Total Tokens | Avg Latency | P95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH-500** | `greedy_n1` | 51.00% (51/100) | 121.7 | 705.0 | 826.6 | 8.45s | 18.52s |
| **MATH-500** | `majority_vote_n4` | **60.00%** (60/100) | 486.7 | 2769.5 | 3256.2 | 12.90s | 22.45s |
| **MATH-500** | `majority_vote_n8` | 59.00% (59/100) | 973.4 | 5464.3 | 6437.7 | 23.71s | 42.53s |
| **MMLU-Pro** | `greedy_n1` | 35.00% (35/100) | 232.4 | 526.6 | 759.0 | 6.33s | 12.34s |
| **MMLU-Pro** | `majority_vote_n4` | **47.00%** (47/100) | 929.8 | 2090.6 | 3020.4 | 9.49s | 15.67s |
| **MMLU-Pro** | `majority_vote_n8` | 44.00% (44/100) | 1859.6 | 4155.7 | 6015.3 | 17.78s | 31.92s |
| **MMLU** | `greedy_n1` | 62.00% (62/100) | 174.9 | 327.4 | 502.4 | 3.91s | 6.02s |
| **MMLU** | `majority_vote_n4` | **67.00%** (67/100) | 699.6 | 1362.8 | 2062.5 | 6.05s | 8.50s |
| **MMLU** | `majority_vote_n8` | 66.00% (66/100) | 1399.3 | 2742.9 | 4142.1 | 11.45s | 16.13s |

### GSM8K Plots

![Accuracy vs Compute Budget](docs/plots/accuracy_vs_budget.png)

![Accuracy vs Completion Tokens](docs/plots/accuracy_vs_tokens.png)

![TTC Strategy Comparison](docs/plots/strategy_comparison.png)

---

## Limitations & What Can Go Wrong

1. **Same mistake across multiple runs**: Majority voting only helps when errors are random. If the 3B model misunderstands a question the same way every time, voting just picks the common wrong answer.
2. **A small model isn't great at judging itself**: In `self_verify`, the same 3B model scores its own answers (`83%` on GSM8K vs `84%` for plain `majority_vote_n4` at ~2.8x the tokens). It often gives 8–10/10 to wrong steps that *look* neat.
3. **Self-refine can second-guess a right answer**: Without a calculator or Python check, asking the model to "check again" sometimes makes it change a correct answer into a wrong one, and running round-by-round is slower (`15.89s` vs `5.83s` for `majority_vote_n4`).
4. **Cut-off answers & GPU memory**: If a long solution hits `max_tokens` before writing `\boxed{}`, extraction falls back or returns `None`. Matching `max_concurrency` to `llama-server -np` keeps parallel requests from blowing past 6 GB VRAM.

---

## Tests

```bash
pytest -v
```
