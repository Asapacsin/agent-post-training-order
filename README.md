# Agent Post-Training Order

**A reproducible research scaffold for studying how training order and successful trajectory types affect multi-turn data-analysis agents.**

This project investigates whether the order of supervised fine-tuning (SFT) and asynchronous group relative policy optimization (GRPO) changes an agent's accuracy, execution efficiency, and ability to recover from tool errors. It uses `Qwen/Qwen3.5-2B` and the data-analysis environment from the [Hugging Face Training Agents Course](https://github.com/huggingface/training-agents-course).

**Status:** implementation and local validation only. No training, teacher generation, paid evaluation, certificate submission, or research results have been produced by this setup. The hypotheses below remain untested.

## Contributions in this repository

The additions under [`research/`](research/) provide:

- **A seven-group experiment design** that separates training order from the composition of successful demonstrations.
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

The prepared Desktop checkout is `Desktop\training-agents-course`. From that directory:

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
  data/        Data contracts; raw trajectories remain private and outside Git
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
