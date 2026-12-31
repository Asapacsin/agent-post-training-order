# Agent Post-Training Order

**A reproducible research scaffold for studying how training order and successful trajectory types affect multi-turn data-analysis agents.**

This project investigates whether the order of supervised fine-tuning (SFT) and asynchronous group relative policy optimization (GRPO) changes an agent's accuracy, execution efficiency, and ability to recover from tool errors. It uses `Qwen/Qwen3.5-2B` and the data-analysis environment from the [Hugging Face Training Agents Course](https://github.com/huggingface/training-agents-course).

**Status:** End-to-end training and evaluation completed for **Base (`A`)**, **Off-Policy Trajectory Distillation / Pure SFT (`B`, `B_noKL`, `B_9b`, `B_9b_5050`)**, **Filtered Async GRPO (`C`)**, **SFT → Filtered Async GRPO (`D`, `D_ema`)**, and **Low-LR Unfiltered GRPO Refinement (`D_refine`, `45.08%`)** on `Qwen/Qwen3.5-2B` (`seed=42`). Public flagship weights: [`Asapacsin/qwen3.5-2b-order-d-refine-s42`](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-refine-s42) (`45.08%`) and [`Asapacsin/qwen3.5-2b-order-d-s42`](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-s42) (`44.88%`); raw rollout traces and prepared datasets remain strictly private on Hugging Face Hub.

**Author:** Pascal Wong · [LinkedIn](https://www.linkedin.com/in/pascal-wong-abb77b170/) · [Hugging Face](https://huggingface.co/Asapacsin) · [Flagship Model (`D_refine`, `45.08%`)](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-refine-s42)

## Empirical Results (`SmolDataEnvs@v1.1` `eval_verified`, 61 tasks × 8 runs = 488 episodes/model)

| Model | Overall Acc | Easy (`n=72`) | Medium (`n=280`) | Hard (`n=136`) | Tool-Error Rate | Error Recovery | Tokens / Ep | Mean Turns | `submit_answer` | Entropy `H` (nats) | `KL(π \|\| π_base)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A` Base** (`Qwen/Qwen3.5-2B`) | `18.85%` | `58.33%` | `14.29%` | `7.35%` | `82.4%` | `13.2%` | `3,123` | `7.85` | `36.3%` | `0.4946` | `0.0000` |
| **`B_noKL` Pure SFT** (`kl=0`, 3 ep) | `33.40%` | `66.67%` | `28.93%` | `25.00%` | `74.6%` | `27.7%` | `2,761` | `6.65` | `73.6%` | `0.1807` | `0.2491` |
| **`B` Pure SFT** (`kl=0.01` + epoch anchor reset, 3 ep) | `36.89%` | `80.56%` | `29.29%` | `29.41%` | `75.6%` | `32.5%` | `2,407` | `6.38` | `74.4%` | `0.1812` | `0.2489` |
| **`B_9b` 9B-GKD** (`JSD_0.8`, 78/22, 2 ep) | `36.27%` | `84.72%` | `33.21%` | `16.91%` | **`65.2%`** | `17.9%` | **`1,404`** | `7.02` | `56.8%` | — | — |
| **`B_9b_5050` 9B-GKD** (`JSD_0.8`, 50/50, 2 ep) | `32.58%` | `83.33%` | `29.29%` | `12.50%` | `67.8%` | `15.7%` | `1,610` | `7.42` | `50.4%` | — | — |
| **`C` Filtered GRPO** (`Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1`) | `39.55%` | **`93.06%`** | `33.93%` | `22.79%` | `85.2%` | `35.1%` | `5,082` | `6.74` | `68.6%` | `0.3951` | `0.0670` |
| **`D` SFT → Filtered GRPO** ([`Asapacsin/qwen3.5-2b-order-d-s42`](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-s42)) | `44.88%` | `87.50%` | `36.79%` | **`38.97%`** | `77.7%` | **`39.8%`** | `3,155` | `5.89` | `88.5%` | `0.1918` | `0.2537` |
| **`D_ema` SFT → EMA-Top32-KL GRPO** ([`Asapacsin/qwen3.5-2b-order-d-ema-s42`](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-ema-s42)) | `39.14%` | `73.61%` | `31.43%` | `36.76%` | `83.4%` | `33.9%` | `4,038` | `6.49` | `81.1%` | — | — |
| **`D_refine` (`D` + 11-step GRPO refinement)** ([`Asapacsin/qwen3.5-2b-order-d-refine-s42`](https://huggingface.co/Asapacsin/qwen3.5-2b-order-d-refine-s42)) | **`45.08%`** | `88.89%` | **`40.36%`** | `31.62%` | `75.8%` | `38.1%` | `2,745` | **`5.63`** | **`91.6%`** | — | — |
| *Teacher reference:* **`Qwen/Qwen3.5-9B`** *(untrained, 4 runs/task)* | *`66.80%`* | *`100.00%`* | *`63.57%`* | *`55.88%`* | *`38.1%`* | *`54.8%`* | *`1,228`* | *`6.17`* | *`80.7%`* | — | — |

**Paired task-bootstrap differences (61 unseen tasks):**
- **`D_refine` (Flagship) − `A` (Base):** **`+26.23 pts` `[+19.47, +32.79]`** (`42W / 1L / 18T`, **`91.6%` `submit_answer`**, **`40.36%` Medium**, **`5.63` mean turns**, **`2,745` tok/ep** — 46% fewer tokens than GRPO-only `C`)
- **`B` (Pure SFT) − `A` (Base):** **`+18.03 pts` `[+11.89, +24.39]`** (`37W / 6L / 18T`, statistically significant; tied with `C` at `+2.66 [-3.28, +9.02]` while using **53% fewer tokens**)
- **`D` (SFT → Filtered GRPO) − `A` (Base):** **`+26.02 pts` `[+19.67, +32.79]`** (`40W / 1L / 20T`)
- **`D` (SFT → Filtered GRPO) − `B` (Pure SFT):** **`+7.99 pts` `[+2.66, +13.93]`** (`27W / 13L / 21T`, statistically significant)
- **`D` (SFT → Filtered GRPO) − `C` (Sor0ush GRPO):** **`+5.33 pts` `[-0.82, +11.68]`** (`20W / 12L / 29T`), with **`+16.18 pts` on Hard tasks (`38.97%` vs `22.79%`)**, **38% fewer tokens (`3,155` vs `5,082`)**, **-7.5 pts lower tool-error rate (`77.7%` vs `85.2%`)**, and **`88.5%` `submit_answer` completion**
- **KL ablation (`B` vs `B_noKL`):** `B − B_noKL = +3.48 pts [-1.23, +8.20]` (not statistically significant); exact token-level measurements over 31,578 unmasked assistant tokens show `β = 0.01` produced virtually identical entropy (`0.1812` vs `0.1807`) and KL-vs-base (`0.2489` vs `0.2491`).

*Methodological notes:* `A, B, C` were evaluated in one shared job (`6b34f33f62d8b2d468cf2f61`); `D` (`6b35468696fdc27e8a60dace`) and `B_noKL` (`6b35f7c496fdc27e8a62cd98`) were evaluated in separate single-model jobs using identical settings (`eval_verified`, 8 samples, `temperature=1.0`, `max_turns=10`, `max_tokens=2048`). All runs use `seed=42`.

## Key Techniques Implemented

- **Off-policy trajectory distillation / SFT (`remote_collect_rollouts.py`, `remote_sft.py`, `data_tools.py`):**
  - **Step-level error masking (SWE-Lego):** Per-step `python_errors` deltas identify error-causing assistant turns; manual labels set `-100` on prompts, tool outputs, and broken error-causing turns so SFT trains only on clean turns and recovery fixes.
  - **Per-task capping (SWE-Gym):** Caps winning demonstrations at `max_per_task = 2` (preferring fewest-turn / shortest-token traces) so easy tasks do not crowd out hard ones.
  - **KL-regularized SFT with per-epoch anchor reset (`KLRegularizedSFTTrainer`, `AnchorResetCallback`):** Supports explicit token-level `KL(π_θ || π_ref)` over unmasked tokens with automatic epoch-boundary reference synchronization.
- **High-signal zero-variance task filtering (`remote_filter_tasks.py`):**
  - Scores the starting checkpoint (`B` or base) × 4 across 945 leak-free candidate tasks (excluding `eval` and `test` datasets/prefixes) and drops `0/4` and `4/4` zero-variance tasks, keeping only borderline high-signal tasks (`386/945` for `B`: 98 Easy, 238 Medium, 50 Hard) for 1-epoch Async GRPO.
- **Exact token-level entropy & KL auditing:** Measures exact Shannon entropy `H(p)` and `KL(π || π_base)` across unmasked assistant tokens.

## Contributions in this repository

The additions under [`research/`](research/) provide:

- **A seven-group experiment design** that separates training order from the composition of successful demonstrations.
- **Reuse of existing GRPO rollouts:** successful conversations from C supply every SFT variant, without a separate teacher-generation job.
- **Explicit trajectory classification** into error-free successes and successful recoveries after real tool errors, with configurable mixtures and reported token distributions.
- **Shared checkpoint dependencies:** E/F/G reuse the same frozen GRPO checkpoint; D reuses B's initial SFT checkpoint. Launching a dependent group never silently repeats an earlier training stage.
- **Assistant-only SFT supervision** with token-budget matching, intact conversations, data provenance checks, and runtime masking checks.
- **Extensions that preserve the course harness:** teacher generation calls the official episode loop; research evaluation adds token telemetry while retaining the original prompts, tools, grader, termination rules, and paired comparison.
- **A single-seed experiment plan** using seed 42, with configurable training budgets and no planned replication runs.
- **Windows PowerShell automation** for previews, detached remote launches, artifact revision freezing, redacted log retrieval, and analysis.
- **Paired statistical reporting** with JSON/CSV exports, task-bootstrap intervals, tables, and plots for the seed-42 comparisons.
- **Cost controls:** all launches preview by default and require an explicit approved spending ceiling. GPU workloads execute through Hugging Face Jobs.

These are research infrastructure contributions. The environment, reward implementation, underlying trainers, and original course scripts are upstream work; they are retained and attributed below.

## Research questions

1. Does GRPO → SFT perform differently from SFT → GRPO under comparable training budgets?
2. Does subsequent SFT preserve or reduce recovery behavior learned during GRPO?
3. Do error-free demonstrations improve execution efficiency while reducing recovery?
4. Do successful recovery demonstrations improve robustness?
5. Does mixing the two demonstration types improve the accuracy–efficiency–recovery trade-off?

The current budget covers seed 42 only. Variation across training seeds is outside this experiment plan.

Naturally occurring recovery is an observational metric. A higher conditional recovery rate alone does not establish causal robustness; controlled error-injection evaluations would be a separate extension.

## Experimental groups

| Group | Training sequence | Reused stage |
|---|---|---|
| A | Base model, no training | Common pinned base |
| B | SFT on combined successful demonstrations | Initial SFT checkpoint for D |
| C | Asynchronous GRPO | Initial GRPO checkpoint for E/F/G; certificate priority |
| D | SFT → asynchronous GRPO | B |
| E | GRPO → SFT on error-free successes | C |
| F | GRPO → SFT on successful error-recovery trajectories | C |
| G | GRPO → SFT on the combined demonstrations | C |

The initial combined set uses a 50:50 ratio by trajectory count. All SFT variants target the same assistant-token budget and report realized counts. Common training tasks, starting weights, evaluation settings, and hyperparameters are recorded in [`experiments.json`](research/configs/experiments.json).

## Quick start on Windows

The prepared Desktop checkout is `Desktop\agent-post-training-order`. From that directory:

```powershell
.\research\scripts\Bootstrap.ps1
.\.venv\Scripts\hf.exe auth login
.\research\scripts\Verify-Environment.ps1

# Preview commands only. Neither command submits a job.
.\research\scripts\Start-Experiment.ps1 -Group C -Seed 42
.\research\scripts\Start-Evaluation.ps1 -Groups C -Seed 42
```

If PowerShell blocks local scripts, invoke a reviewed script with `powershell -ExecutionPolicy Bypass -File .\research\scripts\Start-Experiment.ps1 -Group C`. No machine-wide execution-policy change is needed.

The [execution guide](research/README.md) covers cost-approved launches, teacher pilots, dataset preparation, all experimental groups, checkpoint reuse, monitoring, analysis, and the Final certificate workflow. **Publication of this code does not authorize paid jobs.**

## Layout

```text
research/
  configs/     Experiment matrix, source/model pins, prices, analysis manifest example
  scripts/     PowerShell launchers and standalone remote-script builder/extensions
  data/        Data contracts; raw captured GRPO trajectories remain private and outside Git
  results/     Redacted job logs and analysis inputs, ignored by Git
  analysis/    Paired statistics, CSV/JSON exports, publication figures
  tests/       Lightweight offline source, planning, data, and statistics tests
  docs/        Methodology, costs, implementation review, certificate instructions
scripts/       Original course implementations, unchanged
units/en/      Original course documentation
tests/         Upstream script-parity checks
```

## Reproducibility and attribution

The original checkout is pinned to upstream commit [`cd1a724deffe9fe88f2dcdcb46fb4442f4093355`](https://github.com/huggingface/training-agents-course/commit/cd1a724deffe9fe88f2dcdcb46fb4442f4093355). Original script hashes, dataset pins, and task-list hashes are recorded in [`provenance.json`](research/configs/provenance.json). Generated remote scripts are built from those verified sources and carry the upstream package pins. Runtime artifact revisions are frozen separately after successful jobs.

The original [course README](research/docs/UPSTREAM_README.md), documentation, copyright notices, and [Apache 2.0 license](LICENSE) are retained. Course authors Sergio Paniego and Ben Burtenshaw created the environment integration and course implementations. This repository adds the post-training-order research design and tooling described above; it does not claim authorship of the course or its reported results.

See [validation status and remaining limits](research/docs/VALIDATION.md) before launching cloud experiments.
