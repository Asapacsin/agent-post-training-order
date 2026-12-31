"""Build standalone HF Jobs scripts from verified upstream sources and small extensions.

No upstream source is edited. Generated scripts carry PEP 723 dependencies and
need no local filesystem, GitHub fetch, or running laptop after submission.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Upstream patch anchor changed: {old[:65]!r}")
    return source.replace(old, new, 1)


def official(relative):
    source = (ROOT / relative).read_text(encoding="utf-8")
    pins = json.loads((RESEARCH / "configs/provenance.json").read_text())
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != pins["normalized_source_sha256"][relative]:
        raise ValueError(f"Upstream source changed: {relative}. Review and update provenance first.")
    return source


def body_only(source):
    return replace_once(source, 'if __name__ == "__main__":\n    main()', '')


def fix_local_tokenizer(source):
    old = 'shutil.copyfile(hf_hub_download(base_model, name), os.path.join(output_dir, name))'
    new = ('shutil.copyfile(os.path.join(base_model, name) if os.path.isdir(base_model) '
           'else hf_hub_download(base_model, name), os.path.join(output_dir, name))')
    return replace_once(source, old, new)


def build(kind):
    if kind == "async":
        src = fix_local_tokenizer(official("scripts/unit6/train_async_grpo_data.py"))
        src = replace_once(src, '    return parser.parse_args()', '''    parser.add_argument("--rollouts-push-to", default=None)
    parser.add_argument("--filtered-tasks", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--ema-alpha", type=float, default=0.99)
    parser.add_argument("--kl-top-k", type=int, default=32)
    return parser.parse_args()''')
        for old, new in [('num_train_epochs=1,', 'num_train_epochs=args.epochs,'),
                         ('gradient_accumulation_steps=4,', 'gradient_accumulation_steps=args.gradient_accumulation_steps,'),
                         ('max_completion_length=2048,', 'max_completion_length=args.max_completion_length,'),
                         ('seed=42,', 'seed=args.seed,')]:
            src = replace_once(src, old, new)
        # Support either Sor0ush high-signal filtered tasks or the official 885-task split.
        src = replace_once(src, '    if args.dry_run:\n', '''    if args.filtered_tasks:
        from datasets import load_dataset as _load_ds
        filtered_meta = json.loads(Path(args.filtered_tasks).read_text(encoding="utf-8"))
        wanted_ids = filtered_meta["task_ids"]
        if not wanted_ids:
            raise SystemExit("Filtered task list is empty")
        _train = _load_ds(DATASET_ID, split="train", revision=DATASET_REVISION).to_list()
        _eval = _load_ds(DATASET_ID, split="eval", revision=DATASET_REVISION).to_list()
        _test = _load_ds(DATASET_ID, split="test", revision=DATASET_REVISION).to_list()
        _excl_ds = {r["kaggle_dataset"] for r in _eval + _test}
        _excl_pf = {r["bucket_prefix"] for r in _eval + _test}
        _excl_id = {r["task_id"] for r in _eval + _test}
        _by_id = {r["task_id"]: r for r in _train if r["task_id"] not in _excl_id and r["kaggle_dataset"] not in _excl_ds and r["bucket_prefix"] not in _excl_pf}
        missing = [tid for tid in wanted_ids if tid not in _by_id]
        if missing:
            raise SystemExit(f"Filtered task IDs missing or excluded for leak safety: {len(missing)}")
        split = [_by_id[tid] for tid in wanted_ids]
        split_hash = split_sha256(split)
        if filtered_meta.get("filtered_sha256") and split_hash != filtered_meta["filtered_sha256"]:
            raise SystemExit("Filtered task list hash mismatch")
        args.num_tasks = len(split)
        print(f"[data] using {len(split)} high-signal filtered tasks, sha256 {split_hash[:12]}", flush=True)
    else:
        if split_hash != TRAIN_SPLIT_SHA256 or len(split) != 885:
            raise SystemExit("Research run stopped: official training split changed")
        if args.num_tasks > len(split) or args.num_tasks < 1:
            raise SystemExit("Invalid task count")
    if args.dry_run:
''')
        src = replace_once(src, '        rows = warm_tasks(url, "train", split, args.num_tasks)',
                           '        rows = warm_tasks_with_backoff(url, "train", split, args.num_tasks)')
        src = replace_once(src, '        train = Dataset.from_list([to_row(r, "train") for r in rows])',
                           '''        if len(rows) < max(1, int(0.95 * args.num_tasks)):
            raise SystemExit(f"Too few training tasks warmed ({len(rows)}/{args.num_tasks}); refusing an unmatched run")
        train = Dataset.from_list([to_row(r, "train") for r in rows])''')
        src = replace_once(src, '        trainer.save_model(final)', '''        trainer.save_model(final)
        with open(os.path.join(final, "research_training_summary.json"), "w") as f:
            json.dump({"settings": vars(args), "train_split_sha256": split_hash,
                       "steps_trained": trainer.state.global_step,
                       "training_seconds": time.time() - start,
                       "upstream_commit": "cd1a724deffe9fe88f2dcdcb46fb4442f4093355"}, f, indent=2)''')
        src = replace_once(src, 'write_model_card(final, args.push_to, args.model,',
                           'write_model_card(final, args.push_to, "Qwen/Qwen3.5-2B",')
        src = replace_once(src, '        train = Dataset.from_list([to_row(r, "train") for r in rows])',
                           '        start_rollout_capture(args, rows)\n        train = Dataset.from_list([to_row(r, "train") for r in rows])')
        src = replace_once(src, 'reward_funcs=correct_answer,',
                           'reward_funcs=record_correct_answer if args.rollouts_push_to else correct_answer,')
        src = replace_once(src, 'environment_factory=DataEnv,',
                           'environment_factory=RecordingDataEnv if args.rollouts_push_to else DataEnv,')
        src = replace_once(src, '        trainer = AsyncGRPOTrainer(',
                           '''        _TrainerCls = make_ema_topk_trainer_class(AsyncGRPOTrainer) if args.kl_beta > 0 else AsyncGRPOTrainer
        _kl_kwargs = {"kl_beta": args.kl_beta, "ema_alpha": args.ema_alpha, "kl_top_k": args.kl_top_k} if args.kl_beta > 0 else {}
        trainer = _TrainerCls(**_kl_kwargs,''')
        src = replace_once(src, '            push_private(final, args.push_to, scan_root=args.output_dir)',
                           '            push_private(final, args.push_to, scan_root=args.output_dir)\n            push_captured_rollouts(args)')
        src = body_only(src)
        src += '\n' + (RESEARCH / "scripts/capture_grpo.py").read_text(encoding="utf-8")
        src += '\n' + (RESEARCH / "scripts/ema_topk_grpo.py").read_text(encoding="utf-8")
        src += '\nif __name__ == "__main__":\n    main()\n'
    elif kind in ("eval", "teacher", "teacher-pilot", "score-tasks", "collect-rollouts"):
        src = body_only(official("scripts/unit5/evaluate_data.py"))
        if kind == "eval":
            # Add telemetry only; run_episode, tools, grading and comparison stay identical.
            src = replace_once(src, '"tool_calls": ep["tool_calls"], "method": ep["method"], "answered": ep["answer"] is not None,',
                               '"tool_calls": ep["tool_calls"], "method": ep["method"], "answered": ep["answer"] is not None, "generated_tokens": sum(t for t, _ in ep["turn_stats"]),')
            src = replace_once(src, '"tool_calls", "method")', '"tool_calls", "method", "generated_tokens")')
            src += '\nif __name__ == "__main__":\n    main()\n'
        else:
            # Embed the official training split builder and its constants, without a trainer.
            train_src = official("scripts/unit6/train_async_grpo_data.py")
            wanted = {"MAX_FILE_BYTES", "PER_DATASET", "SPLIT_SEED", "TRAIN_SPLIT_SHA256", "_list_with_retries", "build_train_split", "split_sha256"}
            for node in ast.parse(train_src).body:
                names = {node.name} if isinstance(node, ast.FunctionDef) else {getattr(t, "id", "") for t in node.targets} if isinstance(node, ast.Assign) else set()
                if names & wanted:
                    src += '\n' + ast.get_source_segment(train_src, node) + '\n'
            if kind == "score-tasks":
                src += '\n' + (RESEARCH / "scripts/remote_filter_tasks.py").read_text(encoding="utf-8")
                src += '\nif __name__ == "__main__":\n    score_tasks_main()\n'
            elif kind == "collect-rollouts":
                src += '\n' + (RESEARCH / "scripts/remote_collect_rollouts.py").read_text(encoding="utf-8")
                src += '\nif __name__ == "__main__":\n    collect_rollouts_main()\n'
            else:
                src += '\n' + (RESEARCH / "scripts/remote_teacher.py").read_text(encoding="utf-8")
                src += '\nif __name__ == "__main__":\n    teacher_main()\n'
    elif kind in ("sft", "prepare"):
        src = body_only(fix_local_tokenizer(official("scripts/unit6/sft_harness_traces.py")))
        if kind == "prepare":
            # Prepare runs on cpu-upgrade: drop GPU/vision/tracking-only packages from PEP 723 header.
            for gpu_dep in (
                '#     "trackio==0.47.1",\n',
                '#     "flash-linear-attention==0.6.2",  # fast kernels for Qwen3.5\'s gated DeltaNet layers (else a slow PyTorch fallback)\n',
                '#     "torchvision==0.29.2",  # Qwen3.5 ships a vision processor, loaded and saved with the model\n',
                '#     "pillow==13.0.0",\n',
            ):
                src = replace_once(src, gpu_dep, '')
        src += '\n' + (RESEARCH / "scripts/data_tools.py").read_text(encoding="utf-8")
        src += '\n' + (RESEARCH / "scripts/grpo_rollout_data.py").read_text(encoding="utf-8")
        src += '\n' + (RESEARCH / "scripts/remote_sft.py").read_text(encoding="utf-8")
        entry = 'prepare_main' if kind == 'prepare' else 'research_sft_main'
        src += f'\nif __name__ == "__main__":\n    {entry}()\n'
    else:
        raise ValueError(kind)
    ast.parse(src)
    folder = RESEARCH / ".generated"
    folder.mkdir(exist_ok=True)
    path = folder / f"{kind}.py"
    path.write_text(src, encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["async", "eval", "teacher", "teacher-pilot", "score-tasks", "collect-rollouts", "sft", "prepare"])
    print(build(p.parse_args().kind))
