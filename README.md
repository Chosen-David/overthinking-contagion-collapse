# Overthinking Contagion Collapse

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-23_Passing-2EA44F.svg)](tests/test_core.py)

Official open-source implementation and sanitized audit artifacts for **Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery**.

> **Release note (`v1.0`)**: Initial open-source release corresponding to our pre-holiday submission draft; further code & benchmark updates will be added continuously.

### TL;DR
- **Contagion Diagnosis**: Under short-horizon (`<12%` epoch), finite-budget (`1k–4k` tokens) thinking-mode post-training on `Qwen3` (`0.6B–8B`), token-level on-policy distillation (OPD) from verbose thinking teachers cuts `MATH-500@2048` by **18–22 pp** across Reverse-KL, Forward-KL, JSD, closure filtering, exact `float64` simplex `Stop-Shield`, official `T=0.6` sampling, `Forced-</think>`, and `8B→1.7B` transfer.
- **Mechanism & OOD Spillover**: Verbose thinking teachers trigger a **3.97–4.63×** pre-closing hesitation surge on strictly closed Base prefixes (`n=88`), halving closure hazards and driving out-of-domain `IFEval` drops primarily via truncation spillover.
- **Zero-Teacher Cure**: Discarding the verbose teacher restores native closure across `0.6B`, `1.7B`, and `4B`. Our minimal diagnostic reference **Budget-GRPO** lifts 3-seed `MATH-500@2048` by **+15.8 pp** (`0.6B`) and **+23.9 pp** (`1.7B`), its verifier-free twin **SelfSup-Budget-GRPO** matches supervised accuracy (`49.0%` vs. `49.2%`) while preserving `IFEval`, and published length-aware RL (**Arora & Zanette, 2025**) Pareto-dominates both scales.

---

## Quickstart

### 1. Editable Install & CPU Verification (Zero GPU Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # or: pip install --no-deps -e . in offline environments
pytest -v                      # 23 real-PyTorch unit & regression tests (~0.8s on CPU)
python examples/quickstart_diagnostics.py
```

### 2. Minimal Python API

```python
import torch
from overthink_cure import compute_concise_reward, compute_stop_shielded_rkl

r = compute_concise_reward(think_len=400, roll_max=1536, min_floor=128, concise_bonus=0.55)
p_s = torch.tensor([[0.70, 0.20, 0.05, 0.05]], dtype=torch.float64)
p_t = torch.tensor([[0.05, 0.80, 0.10, 0.05]], dtype=torch.float64)
loss = compute_stop_shielded_rkl(torch.log(p_s), torch.log(p_t), shield_ids=[0, 1], space="prob_simplex")
```

### 3. CLI Training & Tri-Budget Evaluation

After `pip install -e .`, four console entrypoints are available (`overthink-train`, `overthink-eval`, `overthink-diag`, `overthink-stats`):

```bash
# Train zero-teacher Budget-GRPO on Qwen3-0.6B (1.00 Acc·h)
overthink-train \
  --run_id budget_grpo_0p6b_s777 --method budget_grpo \
  --student_model Qwen/Qwen3-0.6B --train_data data/math_train_pool.jsonl \
  --seed 777 --budget_sec 3600 --out_dir outputs/train --ckpt_dir outputs/ckpts

# Evaluate under official Qwen3 stochastic sampling (T=0.6, top_p=0.95, top_k=20, Avg@4)
overthink-eval \
  --run_id budget_grpo_0p6b_s777 --base_model Qwen/Qwen3-0.6B \
  --ckpt_path outputs/ckpts/budget_grpo_0p6b_s777.pt \
  --data_dir data/benchmarks --out_dir outputs/eval/budget_grpo_0p6b_s777 \
  --mode sample --temperature 0.6 --top_p 0.95 --top_k 20 --n_samples 4
```

---

## Key Empirical Results at a Glance (`@2048` Greedy, Equal `1.00 Acc·h`)

| Scale | Method | T / V | GSM8K | MATH-500 | Minerva | AMC23 | IFEval | Uncl (M@2k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0.6B** | Base `Qwen3-0.6B` (0h) | `--/--` | 66.8 | 33.4 | 8.5 | 15.0 | 56.6 | 55.0% |
| **0.6B** | Base `Forced-</think>` (0h) | `--/--` | 73.2 | 46.8 | 11.4 | 30.0 | 58.6 | 0.0% |
| **0.6B** | `Exact-RKL` OPD (1h) | `T/--` | 47.7 | 13.0 | 2.9 | 2.5 | 49.4 | 79.4% |
| **0.6B** | `Stop-Shield` OPD (`f64` simplex, 1h) | `T/--` | 45.9 | 13.6 | 3.7 | 0.0 | 45.8 | 79.2% |
| **0.6B** | `Pure NoThink-4B` RKL (answer-only, 1h) | `T/--` | 70.1 | 36.8 | 9.2 | 20.0 | 56.9 | 53.0% |
| **0.6B** | `Arora & Zanette` (1h, s42) | `--/V` | 69.7 | **55.6** | 12.1 | 27.5 | 56.6 | 23.0% |
| **0.6B** | `Budget-GRPO` (1h, 3-seed mean) | `--/V` | 72.3 | 49.2 | 13.7 | 29.2 | 57.1 | 31.3% |
| **0.6B** | `SelfSup-Budget-GRPO` (1h, 3-seed mean) | `--/--` | 71.2 | 49.0 | 14.1 | 25.0 | 58.6 | 31.7% |
| **1.7B** | Base `Qwen3-1.7B` (0h) | `--/--` | 64.7 | 18.2 | 7.0 | 12.5 | 66.7 | 70.0% |
| **1.7B** | Base `NoThink` / `Forced-</think>` (0h) | `--/--` | 81.9 / 80.7 | 67.8 / 52.0 | 19.1 / 14.7 | 35.0 / 32.5 | 66.5 / 70.4 | 0.0% |
| **1.7B** | `8B→1.7B Exact-RKL` OPD (1h) | `T/--` | 56.5 | 12.6 | 4.0 | 2.5 | 67.3 | 77.8% |
| **1.7B** | `Arora & Zanette` (1h, s42) | `--/V` | 83.1 | 43.2 | 14.7 | 25.0 | 68.4 | 43.2% |
| **1.7B** | `Budget-GRPO` (1h, 3-seed mean) | `--/V` | 82.5 | 42.1 | 15.1 | 24.2 | 68.7 | 43.1% |
| **4B** | Base `Qwen3-4B` → `StrongConcise-4B` (2h) | `--/V` | 70.1 → **90.5** | 21.2 → **45.2** | 9.2 → **19.1** | 10.0 → **15.0** | 77.3 → **79.7** | 64.2% → 40.2% |

*T/V: teacher / verifier (`--/--` = zero teacher, zero labels). See `results/master_audit.json` and `results/paired_stats_v2.json` for complete tri-budget (`@1k/@2k/@4k`) and two-tier statistical tables.*

---

## Paper Artifact & Reproduction Map

| Paper Element | Description | Reproduction Command / Artifact |
|---|---|---|
| **Fig. 1 & Table 1** | Contagion controls vs. RL & official `T=0.6` Avg@4 sampling | `scripts/reproduce_main.sh` (Secs. 3–5) · `results/master_audit.json` |
| **Fig. 2(a)** | 200-item 16-bin empirical survival $S(t)$ & hazard | `overthink-diag survival` · `results/hazard_eq2_v8_200.json`, `results/hazard_w11_stopshield_excess.json` |
| **Fig. 2(b) & Table 2** | 21-arm Pareto plane & core cross-scale scoreboard | `scripts/reproduce_main.sh` (Secs. 2–5) · `results/master_audit.json` |
| **Fig. 3** | Cross-scale tri-budget (`@1k/@2k/@4k`) recovery (`0.6B/1.7B/4B`) | `scripts/reproduce_main.sh` (Secs. 2, 3, 5) · `results/master_audit.json` |
| **Fig. 4 & Table 3** | OOD `IFEval`/`IFBench` NI & principal-stratum decomposition | `overthink-diag ood_common_closed` · `results/ood_common_closed_audit.json` |
| **Table 5** | 13-checkpoint fixed-prefix pre-closing reflection probe | `results/diag_reflection_shift_v11_200.json` |
| **Tables 8–9** | Two-tier item-Holm, unpaired seed-Welch & crossed-RE inference | `overthink-stats` · `results/paired_stats_v2.json` |
| **Table 11** | Non-thinking-teacher `Qwen2.5-7B→1.5B` negative control | `scripts/reproduce_main.sh` (Sec. 6) · `results/master_audit.json` |
| **Table 12 & Ethics** | Compute, latency, decontamination & aborted-run ledger | `results/master_audit.json`, `results/aborted_w9_debug_runs.json`, `results/decontamination_audit.json` |

---

## Methods Implemented (`src/overthink_cure/train.py`)

All 19 experimental arms share a single unified trainer (`--method`):
- **Distillation & Contagion Controls**: `opd_exact_rkl`, `opd_forward_kl`, `opd_jsd`, `opd_closed_filtered`, `opd_sr`, `opd_relay`, `opd_stop_shield` (`--stop_shield_space {prob_simplex,raw_logit}`), `opd_budget_shaped`, `opd_pure_nothink`, `opd_nothink_hybrid`, `crossmode_budget_grpo`, `sft_concise`.
- **Zero-Teacher RL & Baselines**: `budget_grpo`, `selfsup_maj_grpo`, `selfsup_nolen_ttrl`, `vanilla_grpo_nolen`, `dr_grpo`, `arora_zanette`, `thinkprune`.

---

## Repository Structure

```text
.
├── pyproject.toml                  # PEP 621 packaging, optional [dev]/[ood] deps, CLI entrypoints
├── requirements.txt                # Pinned minimum runtime dependencies
├── CONTRIBUTING.md                 # Development and reproducibility guidelines
├── LICENSE                         # Apache-2.0 License
├── SHA256SUMS.json                 # Integrity manifest for all tracked repository files
├── examples/
│   └── quickstart_diagnostics.py   # 60-line CPU quickstart for Stop-Shield, rewards, OOD & stats
├── scripts/
│   └── reproduce_main.sh           # End-to-end reproduction script across all scales & controls
├── src/overthink_cure/
│   ├── __init__.py                 # Top-level public API exports
│   ├── train.py                    # Unified 19-method OPD / SFT / RL trainer
│   ├── eval_tri_budget.py          # Nested @1k/@2k/@4k greedy, sample & forced_close evaluator
│   ├── rewards.py                  # Exact float64 Stop-Shield, RKL/FKL/JSD/PG-RKL, SymPy grader
│   ├── thinking_utils.py           # Strict multi-token </think> parser & Qwen2.5 prompt wrapper
│   ├── diagnostics.py              # Survival/hazard, reflection probe, OOD principal-stratum & decontam
│   └── stats.py                    # Bootstrap, permutation, log-space McNemar, Welch & crossed-RE
├── tests/
│   └── test_core.py                # 23 PyTorch unit & regression tests (CPU-runnable)
└── results/                        # Sanitized, de-identified audit JSON artifacts
```

---

## Data Preparation & Hardware Notes

- **Datasets**: Place JSONL files (`{"id", "task", "prompt", "gold_answer"}`) under `data/`:
  - `data/math_train_pool.jsonl`: union of public GSM8K (`train`) and MATH (`train`) splits (`14,659` prompts; `0.00%` exact overlap with all six evaluation benchmarks).
  - `data/benchmarks/{gsm8k_test,math500_test,minerva_math_test,amc23_test}.jsonl`, plus optional official `ifeval_input_data.jsonl` and `IFBench_test.jsonl`.
- **Hardware**: Unit tests, `examples/quickstart_diagnostics.py`, `overthink-diag`, and `overthink-stats` run on **CPU only** (`<1s`). Training and evaluation run in `bf16` on a single accelerator (`≥24–40 GB` device memory for `0.6B/1.7B` zero-teacher RL; `≥80 GB` device memory for `4B`/`8B` teacher OPD or `4B` self-compression).
- **Provenance**: This repository is a clean, hardware-agnostic refactored release of the paper's training, evaluation, and diagnostic pipeline, bundling sanitized result JSONs and SHA-256 checksums (`SHA256SUMS.json`) for full reproducibility across public HuggingFace checkpoints (`Qwen/Qwen3-0.6B/1.7B/4B/8B` and `Qwen/Qwen2.5-1.5B/7B-Instruct`).

---

## Citation

```bibtex
@misc{wang2026overthinking,
  title  = {Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery},
  author = {Yuanshuo Wang and collaborators},
  year   = {2026},
  url    = {https://github.com/Chosen-David/overthinking-contagion-collapse}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
