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
| Teacher validation pilot, h200 | capped at 30 min | unknown until pilot | ~$2.50 |
| Teacher generation, h200 | assumed 1–2h | ~$5–10 | ~$10 for 2h |
| Tokenization/preparation, CPU upgrade | capped at 1h | up to ~$0.03 | ~$0.03 |
| Seven-model paired eval, a100-large | assumed 1–2h | ~$2.50–5 | ~$10 for 4h |

For the single planned seed (42), the complete seven-group graph needs **two GRPO jobs and four SFT jobs** after reuse. Using the assumptions above, training is about $20.80 and one shared seven-model evaluation adds $2.50–5: **about $23.30–25.80**, excluding teacher data. The timeout exposure is $40 + $20 + $10 = **$70**.

**The current scope is one seed only.** Adding the teacher pilot/generation/preparation allowance of approximately $7.53–12.53 gives **about $31–39 total** for the seven-group research plan under these runtime assumptions. Configured hardware exposure for that set of job attempts is **$82.53**, before optional smoke jobs and separate certificate evaluations. These timeout totals do not guarantee successful completion; additional generation or retries require a separate decision and approval. If the initial C checkpoint already exists, reuse it; do not add another C training charge. A separate early certificate pair evaluation adds its own ~$1.25 estimate / ~$5 timeout exposure if the all-group evaluation is also run later. No three-seed experiment is planned.

Teacher throughput, recovery-example prevalence, and full-trajectory SFT lengths are not yet measured. Additional generation could be necessary to obtain matched datasets. No teacher cost or performance advantage has been demonstrated here.

An ablation that changes only the post-GRPO mixture can reuse C and adds one SFT stage (~$1.70 estimate / $5 exposure), data preparation (up to $0.03), and evaluation (~$1.25 for two models / $5 exposure). Changing GRPO settings adds a new GRPO stage (~$7 estimate / $20 exposure). Changing the shared SFT dataset also changes B and D and must be budgeted as a new graph, not silently mixed with the original one.

`-ApprovedMaxUsd` is a launch acknowledgement checked against the configured hardware-time estimate. The remote timeout controls job duration; the flag is not an account-level billing quota. Reconcile observed job durations and per-model training summaries with the HF billing page before reporting expenditure. GPU hours equal duration times the GPU count (e.g. 40 minutes on h200x2 is about 1.33 GPU-hours). CPU preparation has zero GPU-hours.
