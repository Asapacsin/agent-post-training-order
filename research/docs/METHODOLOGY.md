# Methodology and limitations

All proposed effects are hypotheses. Group C is the first certificate candidate and the common starting checkpoint for E/F/G. B is the common first stage for D. The design uses two distinct GRPO stages and four SFT stages per training seed, rather than repeating common stages for every group.

## Controls

| Component | Recorded setting |
|---|---|
| Base | Qwen/Qwen3.5-2B at the full revision in configs/experiments.json |
| Tasks | Official filtered 885-task train selection and SHA-256; data revision v1.1 |
| GRPO | AsyncGRPOTrainer; 8 generations; 4 accumulation rows; 32,768 tokens/row; 2,048 completion tokens/turn; 9 tool rounds plus final turn; concurrency 64; staleness 4; LR 1e-6; 1 epoch |
| GRPO budget | 90-minute callback under a 2-hour HF Jobs timeout; 885 requested tasks |
| SFT | Full weights; assistant-only loss; AdamW; LR 1e-5; cosine schedule; 5% warmup; batch 1; accumulation 8; BF16; 1 epoch; max length 16,384 |
| SFT token control | At most 500,000 assistant tokens/category, reduced to common feasible budget; realized category budgets within 5% |
| Demonstrations | Fixed pool of successful rollouts already generated during C; one prepared dataset revision for all SFT groups |
| Evaluation | 61 eval_verified tasks; 8 attempts each; temperature 1; ten turns; 2,048 tokens/turn; official tools/grader; same job |
| Training seed | 42 only; no replication runs planned |

Whole trajectories are never truncated. Assistant-only masking includes assistant text and tool-call tokens while excluding user text and tool observations from loss. Preparation requires a generation-aware training template. The remote SFT process additionally inspects the first collated batch for both trained and ignored labels. A paid smoke test must verify actual package/template behavior before interpreting a full run.

## Recovery definition and metrics

Error-free successes have reward 1 and no official harness/tool execution error. Recovery successes have reward 1 after at least one such error. Warnings alone do not count. This categorization measures successful continuation following a naturally encountered error; it does not identify counterfactual recovery ability.

Report accuracy alongside error incidence, conditional recovery, efficiency and termination. A model can increase conditional recovery by changing which tasks experience errors; compare task difficulty and unconditional success too. The analyzer separates infrastructure-failed episodes from tool-error incidence, while also reporting the official hit-error rate, which includes failed episodes. Turn-limit exhaustion means `out_of_turns`; the harness stops at ten turns, so no literal eleventh turn is executed.

## Data boundaries

Never generate SFT demonstrations from eval, eval_verified, test, or hidden certificate tasks. The official builder reads eval metadata only to exclude overlapping Kaggle datasets and file prefixes; that exclusion is not training on eval examples. Gold answers remain in the grading environment. The default demonstrations are captured from the existing online GRPO rollout stream; no separate teacher-generation job is included. Validation is drawn from additional permitted training rows, excluding all official training IDs and public evaluation/test IDs. The manifest reports possible shared source files with the official training tasks. Task-disjoint validation is not evidence of generalization to new data sources.

The initial certificate run uses the complete official 885 tasks. A stricter dataset-disjoint research validation design would require a new training-task partition and new matched checkpoints; do not retroactively claim that the certificate checkpoint held those tasks out.

## Fairness and inference

E/F/G start from exactly the same seed-42 C commit. B and the first stage of D are the same checkpoint. Compare D and G using matching intended SFT and GRPO budgets, while documenting that their intermediate weights differ by design. Async scheduling, dropped zero-variance groups, completion lengths, stale/discarded rollouts, and wall-time cutoffs can produce different realized updates. Record these logs and summaries; equal requested epochs do not guarantee equal realized training compute.

Bootstrap paired task differences within a job. This plan trains each distinct stage with seed 42 only. It does not estimate variation across training seeds or establish that a method difference generalizes across training runs. Do not treat 488 evaluation episodes or thousands of bootstrap draws as thousands of independent training replications. Confidence intervals in this setup quantify task sampling, not all sources of training randomness. Multiple exploratory pairwise comparisons and ablations need an explicit multiplicity/preregistration plan before confirmatory claims.

The shared demonstration pool is produced by C during training, across changing policy versions. B is SFT-only in its parameter updates, while its demonstrations originate from C. This source dependence must be disclosed; the experiment does not isolate performance across independent teacher data sources.

Potential later extensions: controlled error injection on separate authorized validation tasks, a dataset-disjoint validation split with newly trained checkpoints, tokenizer-verified budget ablations, mixture ratios of 25:75 and 75:25, and retention benchmarks unrelated to SmolDataEnvs. These are not implemented experimental results.
