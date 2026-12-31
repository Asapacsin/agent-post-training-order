# Validation status

This file is supplemented by the final setup validation report. Local tests validate source integrity, preserved harness functions, all seven group plans, the seed-42-only restriction, dependency reuse, cost guards, dataset selection/classification, paired statistics, and revision-bearing volume syntax. The upstream parity suite is also run.

Verified on Windows on 2026-12-30:

- Research tests: **33 passed** using `python -m unittest discover -s research/tests -v`.
- Upstream parity suite: **8 passed, 1 skipped**; the skipped optional release-script test refers to a file absent from the official checkout.
- All PowerShell entrypoints: parsed without syntax errors.
- All original Python scripts and all six generated remote entrypoints: compile successfully.
- Installed HF CLI 2.8.0: non-submitting `hf jobs uv run --dry-run` succeeded for C training, paired evaluation, teacher pilot, teacher generation, and data preparation plans.
- Git 2.56.1.windows.1; Python 3.12.10; uv 0.14.0; `pip check` reports no broken local requirements.
- `hf auth whoami` verified account `asapacsin`; authentication tokens were neither printed nor stored in repository files.
- GitHub target was empty before publication; push access was verified with a non-writing Git dry run.

Dry-run plans containing `FREEZE_REQUIRED` demonstrate CLI argument construction only. Such prerequisites are intentionally refused by live launchers until actual artifacts exist and are frozen.

The current default reuses captured Group C rollouts and disables independent teacher generation. Offline tests cover classification from real error counters, ambiguous/missing telemetry rejection, thread-independent snapshot selection, and capture only on initial C. Actual TRL transcript/telemetry joining and category yield still require validation during the first approved cloud run.

Cloud training, optional teacher inference, real tokenizer-mask execution, CUDA kernels, Linux sandbox startup, model upload, and public-task evaluation remain **unexecuted** until the user approves paid work. Static compilation and command previews do not establish that those workloads will complete. Package pins are inherited from the official source and resolved remotely at launch; the setup does not install GPU training dependencies on Windows.

The optional teacher path is disabled and has no measured performance on these tasks. Counts of successful and recovery trajectories, exact SFT token budgets, training outcomes, certificate eligibility of future weights, confidence intervals, GPU utilization, and final charges are unknown. No example output in the repository is a fabricated experimental result; test fixtures are synthetic and isolated in tests.

The initial all-885 GRPO checkpoint does not yet exist because no job has been launched. Its private repository name and immutable revision-lock workflow are prepared. Once the job succeeds, freeze its full commit before running E/F/G, preserving the shared starting point without retraining.

Task-disjoint validation candidates are computed remotely from permitted training data; actual availability and possible source-file overlap are checked and recorded then. Strict dataset-disjoint validation and controlled error-injection robustness tests are future protocol extensions, not current claims.

Publication of the research code does not publish HF model weights or teacher trajectories, authorize paid jobs, or submit a certificate application.
