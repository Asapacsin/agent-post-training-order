"""Appended to the verified official evaluation harness by build_remote.py.

This file intentionally calls the official run_with_retries/run_episode; it
does not implement another agent loop. Do not run this fragment directly.
"""


def permitted_rows(validation_count=32):
    from datasets import load_dataset
    chosen = build_train_split()
    if len(chosen) != 885 or split_sha256(chosen) != TRAIN_SPLIT_SHA256:
        raise SystemExit("Official 885-task training split changed")
    train = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION).to_list()
    evaluation = load_dataset(DATASET_ID, split="eval", revision=DATASET_REVISION).to_list()
    tests = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION).to_list()
    reserved = {r["task_id"] for r in evaluation + tests}
    chosen_ids = {r["task_id"] for r in chosen}
    if chosen_ids & reserved:
        raise SystemExit("Training task ID overlaps eval/test")
    eval_datasets = {r["kaggle_dataset"] for r in evaluation}
    candidates = [r for r in train if r["task_id"] not in chosen_ids | reserved and r["kaggle_dataset"] not in eval_datasets]
    random.Random(0).shuffle(candidates)
    validation = []
    for row in candidates:
        kept, _ = select_tasks([row], MAX_FILE_BYTES)
        if kept:
            validation.append(row)
        if len(validation) == validation_count:
            break
    if len(validation) != validation_count:
        raise SystemExit("Too few separate permitted training tasks for validation")
    train_files = {(r["hf_bucket"], r["bucket_prefix"]) for r in chosen}
    manifest = {
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "official_train_sha256": split_sha256(chosen),
        "train_ids": sorted(chosen_ids),
        "validation_ids": sorted(r["task_id"] for r in validation),
        "validation_source": "additional rows of train, task IDs excluded from official 885 and eval/test",
        "validation_shared_file_prefixes": sum((r["hf_bucket"], r["bucket_prefix"]) in train_files for r in validation),
        "validation_caveat": "Task-disjoint, may share source files/Kaggle datasets; not an out-of-domain validation benchmark",
    }
    return chosen, validation, manifest


def private_dataset_upload(folder, repo_id):
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN", "")
    for path in Path(folder).rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if SECRET_PATTERN.search(text) or (len(token) > 8 and token in text):
                raise SystemExit("Possible credential found in dataset; upload refused")
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo_id).private:
        raise SystemExit("Dataset destination must be private")
    commit = api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=folder,
                               allow_patterns=["*.json", "*.jsonl", "README.md"])
    print(f"[dataset] {repo_id} revision={commit.oid}", flush=True)


def teacher_main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--teacher-id", required=True)
    p.add_argument("--teacher-revision", required=True)
    p.add_argument("--base", default="/models/base")
    p.add_argument("--num-tasks", type=int, default=885)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--validation-tasks", type=int, default=32)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--push-to")
    opts = p.parse_args()
    train, validation, manifest = permitted_rows(opts.validation_tasks)
    rows = validation[:opts.num_tasks] if opts.pilot else train[:opts.num_tasks]
    if not rows:
        raise SystemExit("No tasks")
    # Fixed official settings; teacher uses its own tokenizer, with the same tools and prompts.
    args = parse_args(["--models", opts.teacher, "--num-samples", str(opts.num_samples), "--print-samples", "0"])
    args.tokenizer = opts.teacher
    args.env_url, env_server = start_data_analysis_env(max_sessions=256)
    server = None
    try:
        ready = warm_tasks(args.env_url, "train", rows, len(rows))
        if len(ready) != len(rows):
            raise SystemExit("Some teacher tasks could not be warmed")
        tasks = [{"task_id": r["task_id"], "split": "train", "difficulty_tier": r["difficulty_tier"],
                  "prompt": task_prompt("train", r)} for r in ready]
        if opts.pilot:
            args.dump_runs = True
            args.tokenizer = opts.base
            base_results = evaluate_model("base", opts.base, tasks, args)
            args.tokenizer = opts.teacher
            teacher_results = evaluate_model("teacher", opts.teacher, tasks, args)
            compare({"base": base_results, "teacher": teacher_results})
            print("[pilot] Validation-only evidence. Approve teacher/data rights before full generation.", flush=True)
            return
        if not opts.push_to:
            raise SystemExit("--push-to required for generation")
        server, client = start_vllm(opts.teacher, args)
        row_of = {r["task_id"]: r for r in ready}
        successes, failures, crashes = [], 0, 0
        planned = tasks * opts.num_samples
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            jobs = {pool.submit(run_with_retries, client, opts.teacher, task, args): (i, task) for i, task in enumerate(planned)}
            for future in concurrent.futures.as_completed(jobs):
                i, task = jobs[future]
                try:
                    episode = future.result()
                except PromptMismatch:
                    raise
                except Exception:
                    crashes += 1
                    continue
                if episode["reward"] != 1.0:
                    failures += 1
                    continue
                row = row_of[task["task_id"]]
                messages = json.loads(redact(json.dumps(episode["messages"])))
                successes.append({
                    "trajectory_id": f"{task['task_id']}:{i}", "task_id": task["task_id"],
                    "task_name": task["task_id"], "split": "train", "difficulty_tier": task["difficulty_tier"],
                    "kaggle_dataset": row["kaggle_dataset"], "bucket_prefix": row["bucket_prefix"],
                    "messages": messages, "tools": TOOLS, "reward": episode["reward"],
                    "hit_error": episode["hit_error"], "ended_by": episode["ended_by"],
                    "turns": episode["turns"], "tool_calls": episode["tool_calls"],
                    "generated_tokens": sum(t for t, _ in episode["turn_stats"]),
                    "teacher_model": opts.teacher_id, "teacher_revision": opts.teacher_revision,
                    "dataset_revision": DATASET_REVISION,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
        out = Path("/tmp/teacher-trajectories")
        out.mkdir(exist_ok=True)
        (out / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(successes, key=lambda r: r["trajectory_id"])), encoding="utf-8")
        (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "generation_summary.json").write_text(json.dumps({"planned": len(planned), "successful": len(successes),
            "unsuccessful": failures, "crashes": crashes, "duration_seconds": time.time() - started,
            "teacher": opts.teacher_id, "teacher_revision": opts.teacher_revision}, indent=2))
        private_dataset_upload(out, opts.push_to)
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)
        stop_server(env_server)
