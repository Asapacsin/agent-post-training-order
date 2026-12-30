# Contribution boundaries

This repository contributes the experiment protocol and software under `research/`, the contribution-focused root README, and repository-specific validation automation. It studies post-training order and trajectory composition without claiming a measured improvement.

The original course code is vendored through its Git history and remains in `scripts/` and `units/`. The original course README is preserved as `UPSTREAM_README.md`. Models, datasets, trainers, OpenEnv's sandbox and grader, and upstream results remain attributable to their original authors. This project does not introduce a new GRPO algorithm, a new benchmark, or new measured model capabilities.

Research extensions generate standalone job entrypoints from hash-checked upstream scripts. They expose configuration, enforce checkpoint/data dependencies and privacy, collect telemetry, and add dataset preparation and analysis. Generated files are not maintained copies of the course code and are ignored by Git.

Any publication should cite the course, Qwen, SmolDataEnvs, OpenEnv and TRL according to their official citation instructions, identify the exact commits and artifact revisions used, and clearly separate this project's measured results from upstream illustrations. No experimental outcome is available at setup time.
