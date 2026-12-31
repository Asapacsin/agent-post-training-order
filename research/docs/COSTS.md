# Cost estimates before any launch

USD prices checked on 2026-12-30 using `hf jobs hardware --json` and [HF Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing). Prices are for the complete hardware flavor, not per GPU. Recheck before launch. Jobs are billed while starting/running; storage and other account charges, taxes, retries, additional data generation, and future price changes are not included. Explicit one-attempt launches avoid automatic retry multiplication.

| Hardware | Verified hourly price |
|---|---:|
| h200x2 | $10.00 |
| h200 | $5.00 |
| a100-large | $2.50 |
| cpu-upgrade | $0.03 |

Course runtime reports are estimates, not a promise for this checkpoint, data, or research extension. The [Unit 7 project page](https://github.com/huggingface/training-agents-course/blob/cd1a724deffe9fe88f2dcdcb46fb4442f4093355/units/en/unit7/the-project.mdx) reports about 40 minutes for the full async run and about 30 minutes for two-model evaluation.

| Workload | Assumed runtime | Estimated hardware spend | Timeout exposure |
|---|---|---:|---:|
| C certificate training, h200x2 | ~40–42 min | ~$7 | ~$20 for 2h |
| Certificate paired eval, a100-large | ~30 min | ~$1.25 | ~$5 for 2h |
| Initial certificate path total | | **~$8.25** | **~$25** |
| Optional C smoke, h200x2 | capped at 20 min | depends on startup | ~$3.34 |
| One SFT stage, h200 | ~20 min assumption | ~$1.70 | ~$5 for 1h |
| Capture/reuse of C's existing rollouts | inside the existing C job | no separate generation job | no additional GPU job |
| Tokenization/preparation, CPU upgrade | capped at 1h | up to ~$0.03 | ~$0.03 |
| Seven-model paired eval, a100-large | assumed 1–2h | ~$2.50–5 | ~$10 for 4h |

For the single planned seed (42), the complete seven-group graph needs **two GRPO jobs and four SFT jobs** after reuse. Using the assumptions above, training is about $20.80 and one shared seven-model evaluation adds $2.50–5: **about $23.30–25.80**, plus at most ~$0.03 for CPU data preparation. The timeout exposure is $40 + $20 + $10 = **$70**.

**The current scope is one seed, all seven groups, with existing GRPO rollouts reused for SFT.** No paid teacher pilot or teacher-generation job is planned. The provisional full-study estimate is therefore **about $23–26**, including CPU preparation. Configured hardware exposure for the planned attempts is **$70.03**, before optional smoke jobs or a separately repeated early evaluation. These totals are estimates, not a guarantee that every stage will finish.

For one GRPO → SFT branch, the assumptions give approximately $7 + $1.70 + $1.25 = **$9.95 from scratch**. Once C and its captured rollout archive exist, the added SFT stage plus a separate two-model evaluation is approximately **$2.95**, plus up to $0.03 for one shared CPU preparation job. If several models are evaluated in the same job, share that evaluation expense rather than adding a full separate evaluation charge to each branch.

Checkpoint and dataset reuse are both mandatory in the default graph. C is trained once and supplies E/F/G and their SFT data; B is trained once and supplies D. D still contains a distinct GRPO stage from SFT-initialized weights, needed for the training-order comparison.

The number of clean/recovery successes available from existing rollouts is unmeasured. If too few can be matched reliably, preparation stops and reports the shortfall; it does not automatically retrain C or buy new generation. Data capture adds storage/CPU/upload work within C, so the official runtime remains an approximation. Optional teacher code is disabled and excluded from this budget.

An ablation that changes only the post-GRPO mixture can reuse C and adds one SFT stage (~$1.70 estimate / $5 exposure), data preparation (up to $0.03), and evaluation (~$1.25 for two models / $5 exposure). Changing GRPO settings adds a new GRPO stage (~$7 estimate / $20 exposure). Changing the shared SFT dataset also changes B and D and must be budgeted as a new graph, not silently mixed with the original one.

`-ApprovedMaxUsd` is a launch acknowledgement checked against the configured hardware-time estimate. The remote timeout controls job duration; the flag is not an account-level billing quota. Reconcile observed job durations and per-model training summaries with the HF billing page before reporting expenditure. GPU hours equal duration times the GPU count (e.g. 40 minutes on h200x2 is about 1.33 GPU-hours). CPU preparation has zero GPU-hours.
