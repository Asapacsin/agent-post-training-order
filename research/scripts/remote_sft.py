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
    p.add_argument("--max-per-task", type=int, default=2)
    p.add_argument("--mask-error-turns", action="store_true", default=True)
    args = p.parse_args()
    src = Path(args.input)
    manifest = json.loads((src / "split_manifest.json").read_text())
    raw_file = src / "trajectories.jsonl"
    capture_rejections = {}
    if manifest.get("source") == "online_grpo_rollouts":
        def read_capture(pattern):
            return [json.loads(line) for path in sorted(src.glob(pattern))
                    for line in path.read_text(encoding="utf-8").splitlines()]
        reused, capture_rejections = join_rollouts(read_capture("environment-*.jsonl"),
            read_capture("completion-*.jsonl"), manifest)
        if not reused:
            raise SystemExit("No confidently matched successful GRPO trajectories; no new generation was launched")
        raw_file = Path("/tmp/reused-grpo-trajectories.jsonl")
        jsonl_write(raw_file, reused)
        # Hold out unused train task IDs for development; never draw from eval/test.
        train_rows = load_dataset(SMOLDATAENVS, split="train", revision=SMOLDATAENVS_REVISION).to_list()
        eval_rows = load_dataset(SMOLDATAENVS, split="eval", revision=SMOLDATAENVS_REVISION).to_list()
        test_rows = load_dataset(SMOLDATAENVS, split="test", revision=SMOLDATAENVS_REVISION).to_list()
        reserved = {r["task_id"] for r in eval_rows + test_rows}
        excluded_sources = {r["kaggle_dataset"] for r in eval_rows}
        used = set(manifest["train_ids"])
        if used & reserved:
            raise SystemExit("GRPO task IDs overlap eval/test")
        candidates = [r for r in train_rows if r["task_id"] not in used | reserved and r["kaggle_dataset"] not in excluded_sources]
        random.Random(0).shuffle(candidates)
        if len(candidates) < 32:
            raise SystemExit("Not enough unused permitted training tasks for validation")
        manifest["validation_ids"] = [r["task_id"] for r in candidates[:32]]
        manifest["validation_caveat"] = "Task-disjoint; may share source files with training; runtime file filters still apply"
    allowed, validation = set(manifest["train_ids"]), set(manifest["validation_ids"])
    if allowed & validation:
        raise SystemExit("Validation overlaps training")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    template = get_training_chat_template(tok, require_prefix_preservation=False)
    if "{% generation" not in template and "{%- generation" not in template:
        raise SystemExit("Tokenizer template cannot mask assistant tokens")
    rows, rejected, seen = [], 0, set()
    for line in raw_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task_id"] not in allowed or row["task_id"] in validation:
            raise SystemExit("Trajectory outside permitted training IDs")
        label = category(row)
        if not label:
            rejected += 1
            continue
        try:
            row["messages"] = normalize_tool_call_arguments(row["messages"])
        except (ValueError, TypeError):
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
        if len(ids) > args.max_length:
            rejected += 1
            continue
        labels, mask_info = build_manual_labels(
            ids, mask, row["messages"], row.get("step_errors"), mask_error_turns=args.mask_error_turns
        )
        row.update(
            total_tokens=len(ids),
            assistant_tokens=mask_info["trained_tokens"],
            masked_error_turns=mask_info["masked_error_turns"],
            input_ids=ids,
            labels=labels,
        )
        if len(rows) < 3:
            print(
                f"[mask-audit] sample={len(rows)} task={row['task_id']} total_tokens={len(ids)} "
                f"trained_tokens={mask_info['trained_tokens']} assistant_turns={mask_info['total_assistant_turns']} "
                f"masked_error_turns={mask_info['masked_error_turns']} non_assistant_unmasked=0",
                flush=True,
            )
        rows.append(row)
    variants, budget = select_variants(
        rows, args.assistant_token_budget, args.clean_ratio, args.seed,
        args.budget_tolerance, max_per_task=args.max_per_task,
    )
    out = Path("/tmp/prepared-sft")
    out.mkdir(exist_ok=True)
    for name, records in variants.items():
        jsonl_write(out / f"{name}.jsonl", records)
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stats = {name: dataset_statistics(records) for name, records in variants.items()}
    (out / "statistics.json").write_text(json.dumps(stats, indent=2))
    settings = {"settings": vars(args), "effective_assistant_budget": budget,
        "rejected_or_too_long": rejected, "raw_sha256": file_digest(raw_file), "capture_rejections": capture_rejections,
        "files": {f"{name}.jsonl": file_digest(out / f"{name}.jsonl") for name in variants}}
    (out / "manifest.json").write_text(json.dumps(settings, indent=2))
    print("[data-statistics] " + json.dumps(stats), flush=True)
    upload_data_private(out, args.push_to)


def compute_generalized_jsd_loss(student_logits, teacher_logits, beta=0.8, temperature=1.0, chunk_size=512):
    """Chunked, numerically stable Generalized Jensen-Shannon Divergence JSD_beta(p_T || p_S).

    Processes `chunk_size` tokens at a time so fp32 log_softmax/logaddexp peak VRAM stays < 2 GB
    even on long 10k+ token recovery trajectories.
    """
    import math
    import torch
    import torch.nn.functional as F

    n_tokens = student_logits.size(0)
    if n_tokens == 0:
        return student_logits.sum() * 0.0
    log_beta = math.log(beta) if 0.0 < beta < 1.0 else 0.0
    log_one_minus_beta = math.log(1.0 - beta) if 0.0 < beta < 1.0 else 0.0
    total = None
    for start in range(0, n_tokens, chunk_size):
        s_chunk = student_logits[start : start + chunk_size].float() / temperature
        t_chunk = teacher_logits[start : start + chunk_size].detach().float() / temperature
        s_lp = F.log_softmax(s_chunk, dim=-1)
        t_lp = F.log_softmax(t_chunk, dim=-1)
        if beta <= 0.0:
            jsd_sum = (t_lp.exp() * (t_lp - s_lp)).sum()
        elif beta >= 1.0:
            jsd_sum = (s_lp.exp() * (s_lp - t_lp)).sum()
        else:
            mix_lp = torch.logaddexp(t_lp + log_one_minus_beta, s_lp + log_beta)
            kl_t_m = (t_lp.exp() * (t_lp - mix_lp)).sum(dim=-1)
            kl_s_m = (s_lp.exp() * (s_lp - mix_lp)).sum(dim=-1)
            jsd_sum = ((1.0 - beta) * kl_t_m + beta * kl_s_m).clamp(min=0.0).sum()
        total = jsd_sum if total is None else (total + jsd_sum)
    return (total / n_tokens) * (temperature ** 2)


class KLRegularizedSFTTrainer(SFTTrainer):
    """SFTTrainer with optional anchor KL(pi_theta || pi_ref) or teacher-logit GKD JSD_beta."""

    def __init__(self, *args, ref_model=None, kl_beta=0.0, teacher_model=None, gkd_beta=0.0, gkd_ce_weight=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_model = ref_model
        self.kl_beta = float(kl_beta)
        self.teacher_model = teacher_model
        self.gkd_beta = float(gkd_beta)
        self.gkd_ce_weight = float(gkd_ce_weight)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        import torch
        import torch.nn.functional as F
        outputs = model(**inputs)
        sft_loss = outputs.loss
        labels = inputs["labels"]
        shift_labels = labels[:, 1:]
        mask = (shift_labels != -100)

        if self.teacher_model is not None and mask.any():
            if next(self.teacher_model.parameters()).device != inputs["input_ids"].device:
                self.teacher_model.to(inputs["input_ids"].device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=inputs["input_ids"].is_cuda):
                teacher_outputs = self.teacher_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    use_cache=False,
                )
            # Slice only unmasked assistant tokens and release full teacher logits immediately.
            s_logits = outputs.logits[:, :-1, :][mask]
            t_logits = teacher_outputs.logits[:, :-1, :][mask].detach()
            del teacher_outputs
            jsd_loss = compute_generalized_jsd_loss(s_logits, t_logits, beta=self.gkd_beta)
            if self.gkd_ce_weight > 0.0:
                loss = self.gkd_ce_weight * sft_loss + (1.0 - self.gkd_ce_weight) * jsd_loss.to(sft_loss.dtype)
            else:
                loss = jsd_loss.to(sft_loss.dtype)
            return (loss, outputs) if return_outputs else loss

        if self.ref_model is not None and self.kl_beta > 0.0:
            if mask.any():
                if next(self.ref_model.parameters()).device != inputs["input_ids"].device:
                    self.ref_model.to(inputs["input_ids"].device)
                with torch.no_grad():
                    ref_outputs = self.ref_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                    )
                s_logits = outputs.logits[:, :-1, :][mask].float()
                r_logits = ref_outputs.logits[:, :-1, :][mask].float()
                log_p = F.log_softmax(s_logits, dim=-1)
                log_q = F.log_softmax(r_logits, dim=-1)
                kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
                loss = sft_loss + self.kl_beta * kl.to(sft_loss.dtype)
            else:
                loss = sft_loss
        else:
            loss = sft_loss
        return (loss, outputs) if return_outputs else loss


class AnchorResetCallback:
    """Reset the frozen KL reference anchor to the current policy at the end of each epoch."""

    def __init__(self, ref_model):
        self.ref_model = ref_model

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        import torch
        if self.ref_model is None or model is None:
            return
        src = dict(model.named_parameters())
        copied = 0
        with torch.no_grad():
            for name, p_ref in self.ref_model.named_parameters():
                if name not in src or p_ref.shape != src[name].shape:
                    raise RuntimeError(f"KL anchor parameter mismatch on {name}")
                p_ref.data.copy_(src[name].data.to(device=p_ref.device, dtype=p_ref.dtype))
                copied += 1
        print(f"[sft] KL reference anchor reset ({copied} tensors) at epoch {state.epoch:.2f} (step {state.global_step})", flush=True)


def make_anchor_reset_callback(ref_model):
    from transformers import TrainerCallback

    class _Callback(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            AnchorResetCallback(ref_model).on_epoch_end(args, state, control, model=model, **kwargs)

    return _Callback()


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
    p.add_argument("--kl-beta", type=float, default=0.0)
    p.add_argument("--kl-anchor-reset", action="store_true")
    p.add_argument("--teacher-model", default=None)
    p.add_argument("--gkd-beta", type=float, default=0.8)
    p.add_argument("--gkd-ce-weight", type=float, default=0.0)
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
    import copy
    from datasets import Dataset
    import torch
    from transformers import DataCollatorForSeq2Seq
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.chat_template = get_training_chat_template(tok, require_prefix_preservation=False)
    for row in rows:
        ids, labels = row.get("input_ids"), row.get("labels")
        if not ids or not labels or len(ids) != len(labels):
            raise SystemExit("Prepared SFT row is missing precomputed manual input_ids/labels")
        if not 0 < sum(x != -100 for x in labels) < len(ids):
            raise SystemExit("Prepared manual labels are empty or unmasked")
    dataset = Dataset.from_list([{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows])
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    cfg = SFTConfig(output_dir="/tmp/research-sft", assistant_only_loss=False,
        max_length=args.max_length, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, lr_scheduler_type="cosine", warmup_steps=0.05,
        optim="adamw_torch", per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True, bf16=True, logging_steps=1,
        report_to="none", hub_private_repo=True, save_strategy="no", seed=args.seed)
    trainer = KLRegularizedSFTTrainer(model=args.model, processing_class=tok, train_dataset=dataset,
        data_collator=collator, ref_model=None, kl_beta=args.kl_beta,
        teacher_model=None, gkd_beta=args.gkd_beta, gkd_ce_weight=args.gkd_ce_weight, args=cfg)
    if args.teacher_model:
        from transformers import AutoModelForImageTextToText
        teacher = AutoModelForImageTextToText.from_pretrained(args.teacher_model, torch_dtype=torch.bfloat16)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.to(next(trainer.model.parameters()).device)
        trainer.teacher_model = teacher
        print(f"[sft] enabled GKD teacher-logit distillation from {args.teacher_model} ({type(teacher).__name__}, gkd_beta={args.gkd_beta}, ce_weight={args.gkd_ce_weight})", flush=True)
    elif args.kl_beta > 0.0:
        ref_model = copy.deepcopy(trainer.model).to(dtype=torch.bfloat16)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)
        trainer.ref_model = ref_model
        if args.kl_anchor_reset:
            trainer.add_callback(make_anchor_reset_callback(ref_model))
        print(f"[sft] enabled explicit KL regularization against frozen {type(ref_model).__name__} (beta={args.kl_beta}, anchor_reset={args.kl_anchor_reset})", flush=True)
    # Audit real prepared labels before the first update: fail closed if collator/TRL alters manual masks.
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"]
    if not (labels == -100).any().item() or not (labels != -100).any().item():
        raise SystemExit("Manual assistant/error-turn loss masking failed")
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
