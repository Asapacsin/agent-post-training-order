# Data contracts

Raw teacher records are JSONL with `task_id`, `task_name`, `split` (`train` only),
`difficulty_tier`, `kaggle_dataset`, `bucket_prefix`, `messages`, `tools`, `reward`,
`hit_error`, `ended_by`, `turns`, `tool_calls`, `generated_tokens`, and source revisions.
`hit_error` comes from the official harness and environment's Python error counter,
not a regex over warnings. Successful means reward exactly 1.0. Recovery means
successful with at least one real tool error; it does not imply success under an
intervention or a causal improvement in recovery ability.

The remote data job creates `clean.jsonl`, `recovery.jsonl`, `combined.jsonl`,
`manifest.json`, `split_manifest.json`, and `statistics.json` in a private dataset.
Whole conversations are kept, never truncated through a final answer. Combined
data defaults to 50:50 by conversation count; actual token shares are reported.
All three variants target the same assistant-token budget. Preparation fails if
the realized budgets differ by more than the configured tolerance.

No dataset, model weights, token files, or raw trajectory logs belong in Git.
