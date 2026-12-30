# Upstream implementation review

Upstream: `huggingface/training-agents-course` at `cd1a724deffe9fe88f2dcdcb46fb4442f4093355`. Course docs for Units 5–7 and the relevant Unit 2 trace/SFT scripts were reviewed. The original `scripts/` and `units/` are retained without changes.

| Component | Reuse and research changes |
|---|---|
| unit5/train_grpo_data.py | Verified syntax/source pin; synchronous reference implementation; environment and tool parity checked by upstream tests. Its in-loop 32-task eval slice must not guide research tuning. |
| unit6/train_async_grpo_data.py | AsyncGRPOTrainer, full-885 split, reward, DataEnv, sandbox, saving and private upload reused. Generated extension adds seed/epochs/accumulation/completion flags, realized-run summary, local-mounted tokenizer copying, and fail-closed task-hash/count checks. |
| unit5/evaluate_data.py | Preserved official `run_episode`, startup/probes, tasks, grading, comparison and termination. Extension adds per-episode generated-token counts to records and dump keys only. |
| unit2/generate_traces.py | Design pattern for teacher generation and secret hygiene; MBPP code/tasks are not used as data-analysis demonstrations. |
| unit2/train_sft.py | Assistant-only-loss pattern; optional LoRA not needed for the prepared full-weight path. |
| unit6/sft_harness_traces.py | SFT settings, training template utility, leakage check, serving-file compatibility, secret scanner and private safe-file uploads reused. Research extension loads prepared same-harness JSONL and checks token masks/revisions/budgets. |
| SmolDataEnvs/OpenEnv | Dataset v1.1; OpenEnv/data_analysis_env v1.2.0; environment installation and server requirements remain pinned as upstream. The small table_env example is educational, not the benchmark/research environment. |

The official async defaults match the requested configuration: 8 generations, 4 accumulation rows, token budget 32,768, 2,048 tokens per turn, 9 tool-call rounds, 64 concurrent episodes, staleness 4, LR 1e-6, one epoch, seed 42. The requested 885 tasks must be passed explicitly; upstream defaults to 160. Seed and epoch are literals in upstream, so passing nonexistent official flags would fail. The extension exposes them without editing the upstream script.

The data-analysis environment grades a submitted value using the dataset's string/numeric tolerance grader, with no LLM judge. Gold answers remain in the environment server. `run_episode` records whether real Python/tool errors occurred; successful recovery data are classified using that signal plus final reward, not warning text.

Sandbox reuse includes a distinct unprivileged Linux user per session, a clean server/session environment, seccomp network blocking, execution/resource limits, an audit hook, and startup escape probes. The Windows RTX 4050 is for editing and lightweight tests; running the Linux sandbox locally is not part of setup. Remote Jobs preserve those Linux isolation assumptions.

The published OpenCode traces use a different system prompt and tool vocabulary. Unit 6 documents poor transfer to the two-tool course harness. The prepared generator therefore calls the exact official two-tool episode loop on training tasks. A 27B Qwen teacher is a proposed affordable candidate that needs a validation pilot; no same-harness performance is assumed from its size or from OpenCode's reported 397B result.

Generated standalone scripts are deliberately ignored by Git: the maintained contributions are the small builder and extensions, with hash-checked upstream inputs. Each submitted job ledger records the generated-script and configuration hashes. Course documentation publishing workflows are restricted to the upstream repository so this research repo does not attempt to deploy official HF course pages.
