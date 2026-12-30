# Execution guide

The repository's [main README](../README.md) describes the research contributions. This guide documents how to execute the prepared setup. Run commands from the repository root. Python 3.12+, Git, the pinned local tooling, and a Hugging Face account with Jobs credit are required. No local GPU packages or model weights are needed.

## Environment

```powershell
.\research\scripts\Bootstrap.ps1
.\.venv\Scripts\hf.exe auth login
.\research\scripts\Verify-Environment.ps1
.\.venv\Scripts\hf.exe jobs hardware
```

Authenticate interactively; never pass a literal token on a command line or save it in this repository. Course token permissions: read/write/create your repositories and start/manage Jobs. `hf auth whoami` must identify your account. The prepared scripts default to `asapacsin`; change `-Username` and `DEFAULT_USER` for another account. Launch-time verification rejects a different authenticated namespace.

Git's Windows ownership check can report the cloned directory as owned by `BUILTIN/Administrators`. A per-command exception for this verified checkout works without disabling the check globally:

```powershell
git -c safe.directory="$PWD" status
```

## Preview the certificate run

```powershell
.\research\scripts\Start-Experiment.ps1 -Group C -Seed 42
.\research\scripts\Start-Evaluation.ps1 -Groups C -Seed 42
```

The first preview uses 885 tasks, two H200 GPUs, a two-hour remote timeout, a 90-minute training budget, and a private output repository: `asapacsin/qwen3.5-2b-order-c-s42`. Before a checkpoint exists, dependent previews show `FREEZE_REQUIRED` as their revision. This is an explicit prerequisite, not a runnable model revision.

No launcher submits work without `-Launch`. After reviewing and approving the [cost estimates](docs/COSTS.md), these are the concrete launch commands. They are documented here for future use; they were **not executed during setup**:

```powershell
# Optional short remote smoke run; its checkpoint has a separate -smoke suffix.
.\research\scripts\Start-Experiment.ps1 -Group C -Seed 42 -Smoke -Launch -ApprovedMaxUsd 3.34

# Initial full asynchronous GRPO run: estimated ~$7; hardware ceiling ~$20.
.\research\scripts\Start-Experiment.ps1 -Group C -Seed 42 -Launch -ApprovedMaxUsd 20
.\research\scripts\Monitor-Job.ps1 -JobId ACTUAL_JOB_ID -Follow

# Only after the job completed successfully:
.\research\scripts\Freeze-Artifact.ps1 -Artifact C -Seed 42

# Public-task evaluation of base and C in one job: estimated ~$1.25; ceiling ~$5.
.\research\scripts\Start-Evaluation.ps1 -Groups C -Seed 42 -Launch -ApprovedMaxUsd 5
.\research\scripts\Monitor-Job.ps1 -JobId ACTUAL_EVALUATION_JOB_ID
```

Remote scripts are standalone PEP 723 scripts uploaded by the CLI. `--detach` means the remote job continues after the terminal closes or the PC shuts down. Local log following can disconnect without canceling the job. Use `hf jobs inspect JOB_ID` to verify final success; reaching the end of a log stream does not establish success. The monitoring wrapper saves redacted logs and extracts all `[compare]` lines.

The launcher refuses an existing output repo or a previously submitted stage. This prevents accidental repeat billing and checkpoint overwrites. For a failed pilot, inspect the failure, retain its ledger, and use a separate checkout/experiment namespace for a deliberate retry; do not delete the ledger to bypass this check.

## Official commands for reference

These use the untouched course scripts and their defaults. The research launcher additionally pins mounted model revisions, checks upstream source hashes, records configuration/job metadata, and exposes the seed. The official async script itself has **no `--seed` flag**.

```powershell
# Official Unit 6 command, prepared only:
.\.venv\Scripts\hf.exe jobs uv run --detach --flavor h200x2 --timeout 2h `
  -s HF_TOKEN scripts/unit6/train_async_grpo_data.py `
  --model Qwen/Qwen3.5-2B --num-tasks 885 --time-budget-min 90 `
  --push-to asapacsin/qwen3.5-2b-order-c-s42

# Official Unit 7 evaluation form, after training, prepared only:
.\.venv\Scripts\hf.exe jobs uv run --detach --flavor a100-large --timeout 2h `
  -v hf://asapacsin/qwen3.5-2b-order-c-s42:/models/mine:ro `
  scripts/unit5/evaluate_data.py `
  --models Qwen/Qwen3.5-2B /models/mine --num-samples 8 --dump-runs
```

The research evaluation preserves `Qwen/Qwen3.5-2B` and `/models/mine` as the displayed comparison names while serving the base from a pinned read-only volume. It adds generated-token telemetry. Public evaluation receives no token: private weights are mounted by the platform.

## Teacher pilot and data preparation

Candidate teacher: `Qwen/Qwen3.5-27B`, pinned in the configuration, on one H200. This is a cost-conscious candidate, **not a teacher demonstrated to succeed in this harness**. The course's 397B teacher has reported OpenCode results, but those results do not establish performance in this two-tool harness. First approve a small validation-only comparison against the base model. Review model/dataset licenses and that evidence before approving generation. A pilot on ten tasks is preliminary evidence, not a research result.

```powershell
.\research\scripts\Start-Teacher.ps1 -Pilot                     # preview
# Only after cost approval (ceiling ~$2.50):
.\research\scripts\Start-Teacher.ps1 -Pilot -Launch -ApprovedMaxUsd 2.5
.\research\scripts\Monitor-Job.ps1 -JobId ACTUAL_TEACHER_PILOT_JOB

# After inspecting pilot performance and authorizing model/data use:
.\research\scripts\Start-Teacher.ps1 -TeacherApproved -Launch -ApprovedMaxUsd 10
.\research\scripts\Monitor-Job.ps1 -JobId ACTUAL_GENERATION_JOB
.\research\scripts\Freeze-Artifact.ps1 -Artifact raw

# CPU preparation job; exact token counts and masks use the pinned base tokenizer.
.\research\scripts\Prepare-Datasets.ps1                         # preview
.\research\scripts\Prepare-Datasets.ps1 -Launch -ApprovedMaxUsd 0.03
.\research\scripts\Freeze-Artifact.ps1 -Artifact prepared
```

Generation runs the same `run_episode` loop as evaluation on training tasks only. The environment's reward and error counters determine categories. Failed trajectories are excluded. Gold answers never become prompts or SFT fields. The generator redacts known secret patterns and refuses an upload containing a remaining pattern or the actual job token. Datasets and models remain private.

Preparation selects whole traces up to 16,384 total tokens, builds the three variants, and reports actual lengths and assistant/context token distributions. The configured 500,000 assistant-token ceiling may be reduced to the smallest available category. Preparation fails if the category budgets cannot be matched within 5%; it does not fabricate or repeat traces to fill the shortfall. Increase data coverage or preregister a revised budget if needed.

The additional validation tasks come from unused rows of the permitted `train` data and are disjoint by task ID from the 885 official tasks. They may share files or Kaggle sources with training; that overlap is reported in the split manifest. This is development validation, not an out-of-domain robustness claim. Official `eval`, `eval_verified`, and `test` tasks must never be used for SFT, teacher training data, or hyperparameter tuning.

## Execute the experimental graph

Stage C above is reused; do not train it again for E, F, or G. B is the reusable initial SFT stage for D. After preparing the shared dataset:

```powershell
# Preview any group:
.\research\scripts\Start-Experiment.ps1 -Group B -Seed 42
.\research\scripts\Start-Experiment.ps1 -Group D -Seed 42
.\research\scripts\Start-Experiment.ps1 -Group E -Seed 42
.\research\scripts\Start-Experiment.ps1 -Group F -Seed 42
.\research\scripts\Start-Experiment.ps1 -Group G -Seed 42

# Cost-approved execution, one completed stage at a time:
.\research\scripts\Start-Experiment.ps1 -Group B -Seed 42 -Launch -ApprovedMaxUsd 5
# Monitor B's actual job until success, then:
.\research\scripts\Freeze-Artifact.ps1 -Artifact B -Seed 42
.\research\scripts\Start-Experiment.ps1 -Group D -Seed 42 -Launch -ApprovedMaxUsd 20
.\research\scripts\Start-Experiment.ps1 -Group E -Seed 42 -Launch -ApprovedMaxUsd 5
.\research\scripts\Start-Experiment.ps1 -Group F -Seed 42 -Launch -ApprovedMaxUsd 5
.\research\scripts\Start-Experiment.ps1 -Group G -Seed 42 -Launch -ApprovedMaxUsd 5
# Monitor each job and freeze D/E/F/G after success, before evaluating them.
```

The experiment plan uses **seed 42 only**. Seeds 43 and 44 are not planned and are rejected by the current launch configuration. Train B and C once, reuse them for their descendants, and keep the teacher/prepared dataset revision fixed across all groups. Default SFT data are teacher demonstrations, not rollouts sampled from C. Self-generated post-GRPO SFT data would be a distinct ablation with a newly recorded source checkpoint and data artifact.

```powershell
# All compared groups in one job, always including A first internally:
.\research\scripts\Start-Evaluation.ps1 -Groups A,B,C,D,E,F,G -Seed 42
# After approving a four-hour evaluation hardware ceiling (~$10):
.\research\scripts\Start-Evaluation.ps1 -Groups A,B,C,D,E,F,G -Seed 42 -Launch -ApprovedMaxUsd 10
```

Training artifacts are immutable full-commit locks in `research/state/artifacts.json`. Inputs use read-only mounts at those commits. Copy this small file and `state/jobs.json` to secure storage if moving machines; no model weights need to be downloaded locally. All jobs and their configuration/source hashes, dependencies, output repository IDs, approval ceilings, and observed statuses are recorded. Raw data, results, credentials, `.venv`, and runtime state are ignored by Git.

## Analysis

Download the final logs with `Monitor-Job.ps1`. Copy the example manifest to a new file and replace the placeholder paths with actual job logs, mapping displayed model names to groups and recording the training seed. Do not combine unrelated jobs into one paired comparison.

```powershell
.\research\scripts\Analyze-Results.ps1 -Manifest research/configs/analysis-manifest.json
# Or analyze one actual job directly:
.\.venv\Scripts\python.exe research/analysis/analyze.py --logs research/results/ACTUAL_JOB_ID.log
```

The analyzer writes episode records, model metrics, difficulty breakdowns, all within-job paired comparisons, 5,000-draw task-bootstrap 95% intervals, better/worse/tied counts, Markdown tables, SVG/PDF/PNG figures, and single-seed comparison summaries. It rejects missing samples or unmatched task sets. Generated-token counts are available from the research evaluation extension; unmodified official logs produce `null` for that metric. The log comparison line remains the official one.

Record realized training time and optimizer steps from `research_training_summary.json` in each private model repo. Monitoring records remote wall time and an estimated GPU-hour/cost ledger; use actual HF billing to reconcile charges. Task-bootstrap intervals describe uncertainty over tasks conditional on a trained model. A single training seed cannot establish statistical significance between training methods.

## Final certificate

Follow [the certificate procedure](docs/CERTIFICATE.md). Public-task evaluation must compare C with the base in the same job. Keep the model private until you approve publication; making this GitHub code repository public does not make any HF model public. The setup does not publish HF weights or submit to the certificate portal.
