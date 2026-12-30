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
        src = replace_once(src, '    return parser.parse_args()', '''    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    return parser.parse_args()''')
        for old, new in [('num_train_epochs=1,', 'num_train_epochs=args.epochs,'),
                         ('gradient_accumulation_steps=4,', 'gradient_accumulation_steps=args.gradient_accumulation_steps,'),
                         ('max_completion_length=2048,', 'max_completion_length=args.max_completion_length,'),
                         ('seed=42,', 'seed=args.seed,')]:
            src = replace_once(src, old, new)
        # Fix task identity and retain the official full-885 path for certificate work.
        src = replace_once(src, '    if args.dry_run:\n', '''    if split_hash != TRAIN_SPLIT_SHA256 or len(split) != 885:
        raise SystemExit("Research run stopped: official training split changed")
    if args.num_tasks > len(split) or args.num_tasks < 1:
        raise SystemExit("Invalid task count")
    if args.dry_run:
''')
        src = replace_once(src, '        train = Dataset.from_list([to_row(r, "train") for r in rows])',
                           '''        if len(rows) != args.num_tasks:
            raise SystemExit("Some requested training tasks could not be warmed; refusing an unmatched run")
        train = Dataset.from_list([to_row(r, "train") for r in rows])''')
        src = replace_once(src, '        trainer.save_model(final)', '''        trainer.save_model(final)
        with open(os.path.join(final, "research_training_summary.json"), "w") as f:
            json.dump({"settings": vars(args), "train_split_sha256": split_hash,
                       "steps_trained": trainer.state.global_step,
                       "training_seconds": time.time() - start,
                       "upstream_commit": "cd1a724deffe9fe88f2dcdcb46fb4442f4093355"}, f, indent=2)''')
        src = replace_once(src, 'write_model_card(final, args.push_to, args.model,',
                           'write_model_card(final, args.push_to, "Qwen/Qwen3.5-2B",')
    elif kind in ("eval", "teacher", "teacher-pilot"):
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
            src += '\n' + (RESEARCH / "scripts/remote_teacher.py").read_text(encoding="utf-8")
            src += '\nif __name__ == "__main__":\n    teacher_main()\n'
    elif kind in ("sft", "prepare"):
        src = body_only(fix_local_tokenizer(official("scripts/unit6/sft_harness_traces.py")))
        src += '\n' + (RESEARCH / "scripts/data_tools.py").read_text(encoding="utf-8")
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
    p.add_argument("kind", choices=["async", "eval", "teacher", "teacher-pilot", "sft", "prepare"])
    print(build(p.parse_args().kind))
