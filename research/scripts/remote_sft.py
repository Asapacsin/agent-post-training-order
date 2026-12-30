"""Appended to the official SFT utilities; runs only in a remote HF Job."""


def upload_data_private(folder, repo_id):
    from pathlib import Path
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN", "").encode()
    for path in Path(folder).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            if SECRET_PATTERN.search(data) or (len(token) > 8 and token in data):
                raise SystemExit("Possible secret in prepared data; upload refused")
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo_id).private:
        raise SystemExit("Dataset must remain private")
    commit = api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=folder,
                               allow_patterns=["*.json", "*.jsonl"])
    print(f"[dataset] {repo_id} revision={commit.oid}", flush=True)


def prepare_main():
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/data/raw")
    p.add_argument("--tokenizer", default="/models/base")
    p.add_argument("--push-to", required=True)
    p.add_argument("--assistant-token-budget", type=int, default=500000)
    p.add_argument("--clean-ratio", type=float, default=0.5)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget-tolerance", type=float, default=0.05)
    args = p.parse_args()
    src = Path(args.input)
    manifest = json.loads((src / "split_manifest.json").read_text())
    allowed, validation = set(manifest["train_ids"]), set(manifest["validation_ids"])
    if allowed & validation:
        raise SystemExit("Validation overlaps training")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    template = get_training_chat_template(tok, require_prefix_preservation=False)
    if "{% generation" not in template and "{%- generation" not in template:
        raise SystemExit("Tokenizer template cannot mask assistant tokens")
    rows, rejected, seen = [], 0, set()
    for line in (src / "trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task_id"] not in allowed or row["task_id"] in validation:
            raise SystemExit("Trajectory outside permitted training IDs")
        label = category(row)
        if not label:
            rejected += 1
            continue
        # De-duplicate exact traces without removing independent successful attempts.
        digest = hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        encoded = tok.apply_chat_template(row["messages"], tools=row["tools"], chat_template=template,
            tokenize=True, return_dict=True, return_assistant_tokens_mask=True, enable_thinking=False)
        mask = encoded.get("assistant_masks")
        ids = encoded["input_ids"]
        if mask is None or len(mask) != len(ids) or not 0 < sum(mask) < len(ids):
            raise SystemExit("Assistant masking is empty, invalid, or covers all context")
        if len(ids) > args.max_length:
            rejected += 1
            continue
        row.update(total_tokens=len(ids), assistant_tokens=sum(mask))
        rows.append(row)
    variants, budget = select_variants(rows, args.assistant_token_budget, args.clean_ratio, args.seed, args.budget_tolerance)
    out = Path("/tmp/prepared-sft")
    out.mkdir(exist_ok=True)
    for name, records in variants.items():
        jsonl_write(out / f"{name}.jsonl", records)
    shutil.copyfile(src / "split_manifest.json", out / "split_manifest.json")
    stats = {name: dataset_statistics(records) for name, records in variants.items()}
    (out / "statistics.json").write_text(json.dumps(stats, indent=2))
    settings = {"settings": vars(args), "effective_assistant_budget": budget,
        "rejected_or_too_long": rejected, "raw_sha256": file_digest(src / "trajectories.jsonl"),
        "files": {f"{name}.jsonl": file_digest(out / f"{name}.jsonl") for name in variants}}
    (out / "manifest.json").write_text(json.dumps(settings, indent=2))
    print("[data-statistics] " + json.dumps(stats), flush=True)
    upload_data_private(out, args.push_to)


def research_sft_main():
    from pathlib import Path
    import time
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--variant", choices=["clean", "recovery", "combined"], required=True)
    p.add_argument("--data-dir", default="/data/sft")
    p.add_argument("--push-to", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    args = p.parse_args()
    data_root = Path(args.data_dir)
    manifest = json.loads((data_root / "manifest.json").read_text())
    data_file = data_root / f"{args.variant}.jsonl"
    if file_digest(data_file) != manifest["files"][data_file.name]:
        raise SystemExit("Prepared dataset hash changed")
    splits = json.loads((data_root / "split_manifest.json").read_text())
    rows = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise SystemExit("Empty SFT data")
    for row in rows:
        if category(row) is None or row["task_id"] not in splits["train_ids"] or row["task_id"] in splits["validation_ids"]:
            raise SystemExit("Ineligible SFT row")
    check_no_eval_datasets([r["task_id"] for r in rows])
    from datasets import Dataset
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.chat_template = get_training_chat_template(tok, require_prefix_preservation=False)
    dataset = Dataset.from_list([{k: r[k] for k in ("messages", "tools", "chat_template_kwargs")} for r in rows])
    cfg = SFTConfig(output_dir="/tmp/research-sft", assistant_only_loss=True,
        max_length=args.max_length, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, lr_scheduler_type="cosine", warmup_steps=0.05,
        optim="adamw_torch", per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True, bf16=True, logging_steps=1,
        report_to="none", hub_private_repo=True, save_strategy="no", seed=args.seed)
    trainer = SFTTrainer(model=args.model, processing_class=tok, train_dataset=dataset, args=cfg)
    # Audit real prepared labels before the first update: fail closed on unsupported TRL masks.
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"]
    if not (labels == -100).any().item() or not (labels != -100).any().item():
        raise SystemExit("Assistant-only loss masking failed")
    started = time.time()
    trainer.train()
    final = "/tmp/research-sft/final"
    trainer.save_model(final)
    make_servable(final, args.model)
    summary = {"settings": vars(args), "steps": trainer.state.global_step,
        "training_seconds": time.time() - started, "data_sha256": file_digest(data_file),
        "assistant_tokens_per_epoch": sum(r["assistant_tokens"] for r in rows),
        "total_tokens_per_epoch": sum(r["total_tokens"] for r in rows)}
    Path(final, "research_training_summary.json").write_text(json.dumps(summary, indent=2))
    write_model_card(final, args.push_to, "Qwen/Qwen3.5-2B", "SFT", "research/scripts/remote_sft.py", [])
    push_private(final, args.push_to, scan_root="/tmp/research-sft")
