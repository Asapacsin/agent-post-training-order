"""Appended to the verified official evaluation harness by build_remote.py.

Implements Sor0ush's high-signal task filtering (Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1):
roll out the base model 4 times per clean candidate task (up to 12 per dataset, excluding
eval/test datasets and prefixes), drop zero-variance tasks (0/4 or 4/4 solved), and save
only borderline high-signal tasks (1/4, 2/4, 3/4) to a private HF dataset.
"""


def select_borderline_tasks(task_scores, num_samples=4, min_solved=1, max_solved=None):
    """Keep only tasks with non-zero variance (min_solved <= solved <= max_solved)."""
    if max_solved is None:
        max_solved = num_samples - 1
    kept = []
    dropped_zero = 0
    dropped_all = 0
    for item in task_scores:
        solved = item["solved"]
        if solved < min_solved:
            dropped_zero += 1
        elif solved > max_solved:
            dropped_all += 1
        else:
            kept.append(item)
    return kept, {"kept": len(kept), "dropped_zero": dropped_zero, "dropped_all": dropped_all}


def build_candidate_pool(per_dataset=12):
    """Leak-free SmolDataEnvs train candidates excluding eval AND test datasets/prefixes."""
    from datasets import load_dataset
    train = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION).to_list()
    evals = load_dataset(DATASET_ID, split="eval", revision=DATASET_REVISION).to_list()
    tests = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION).to_list()
    excluded_datasets = {r["kaggle_dataset"] for r in evals + tests}
    excluded_prefixes = {r["bucket_prefix"] for r in evals + tests}
    excluded_ids = {r["task_id"] for r in evals + tests}
    rows = [
        r for r in train
        if r["task_id"] not in excluded_ids
        and r["kaggle_dataset"] not in excluded_datasets
        and r["bucket_prefix"] not in excluded_prefixes
    ]
    keys = sorted({(r["hf_bucket"], r["bucket_prefix"]) for r in rows})
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        listed = dict(zip(keys, pool.map(lambda k: _list_with_retries(*k), keys)))

    def lister(bucket, prefix):
        if listed[(bucket, prefix)] is None:
            raise RuntimeError("listing failed")
        return listed[(bucket, prefix)]

    kept, _ = select_tasks(sorted(rows, key=lambda r: r["task_id"]), MAX_FILE_BYTES, lister=lister)
    tiers = ("hard", "medium", "easy")
    by_dataset = defaultdict(lambda: defaultdict(list))
    for r in kept:
        by_dataset[r["kaggle_dataset"]][r["difficulty_tier"]].append(r)
    chosen = []
    for ds in sorted(by_dataset):
        pools = by_dataset[ds]
        picked = []
        while len(picked) < per_dataset and any(pools[t] for t in tiers):
            for t in tiers:
                if pools[t] and len(picked) < per_dataset:
                    picked.append(pools[t].pop(0))
        chosen.extend(picked)
    random.Random(SPLIT_SEED).shuffle(chosen)
    return chosen


def score_tasks_main():
    from huggingface_hub import HfApi
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/models/base")
    p.add_argument("--tokenizer", default="/models/base")
    p.add_argument("--per-dataset", type=int, default=12)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--min-solved", type=int, default=1)
    p.add_argument("--max-solved", type=int, default=3)
    p.add_argument("--push-to", required=True)
    opts = p.parse_args()

    candidates = build_candidate_pool(per_dataset=opts.per_dataset)
    print(f"[filter] candidate pool: {len(candidates)} tasks (per_dataset={opts.per_dataset})", flush=True)
    if not candidates:
        raise SystemExit("No candidate tasks found")

    args = parse_args(["--models", opts.model, "--num-samples", str(opts.num_samples), "--print-samples", "0"])
    args.tokenizer = opts.tokenizer
    args.env_url, env_server = start_data_analysis_env(max_sessions=256)
    server = None
    try:
        ready = warm_tasks(args.env_url, "train", candidates, len(candidates))
        print(f"[filter] warmed {len(ready)}/{len(candidates)} candidate tasks", flush=True)
        tasks = [
            {"task_id": r["task_id"], "split": "train", "difficulty_tier": r["difficulty_tier"],
             "prompt": task_prompt("train", r)}
            for r in ready
        ]
        server, client = start_vllm(opts.model, args)
        counts = {t["task_id"]: {"solved": 0, "runs": 0, "crashes": 0, "tier": t["difficulty_tier"]} for t in tasks}
        planned = tasks * opts.num_samples
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            jobs = {pool.submit(run_with_retries, client, opts.model, task, args): task for task in planned}
            for future in concurrent.futures.as_completed(jobs):
                task = jobs[future]
                entry = counts[task["task_id"]]
                try:
                    ep = future.result()
                except PromptMismatch:
                    raise
                except Exception:
                    entry["crashes"] += 1
                    continue
                entry["runs"] += 1
                if ep["reward"] == 1.0:
                    entry["solved"] += 1

        ordered_scores = [
            {"task_id": t["task_id"], "difficulty_tier": t["difficulty_tier"],
             "solved": counts[t["task_id"]]["solved"], "runs": counts[t["task_id"]]["runs"],
             "crashes": counts[t["task_id"]]["crashes"]}
            for t in tasks
        ]
        kept, summary = select_borderline_tasks(ordered_scores, opts.num_samples, opts.min_solved, opts.max_solved)
        if not kept:
            raise SystemExit("No borderline high-signal tasks remained after filtering")
        filtered_ids = [item["task_id"] for item in kept]
        buckets = Counter(item["solved"] for item in kept)
        tiers = Counter(item["difficulty_tier"] for item in kept)
        mean_base_reward = sum(item["solved"] for item in kept) / (len(kept) * opts.num_samples)
        meta = {
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "per_dataset": opts.per_dataset,
            "split_seed": SPLIT_SEED,
            "num_samples": opts.num_samples,
            "min_solved": opts.min_solved,
            "max_solved": opts.max_solved,
            "candidates_total": len(ordered_scores),
            "kept_total": len(filtered_ids),
            "dropped_zero": summary["dropped_zero"],
            "dropped_all": summary["dropped_all"],
            "pass_rate_buckets": {f"{k}/{opts.num_samples}": v for k, v in sorted(buckets.items())},
            "tiers": dict(tiers),
            "mean_base_reward_kept": round(mean_base_reward, 4),
            "duration_seconds": round(time.time() - started, 1),
            "filtered_sha256": hashlib.sha256("\n".join(filtered_ids).encode()).hexdigest(),
            "task_ids": filtered_ids,
        }
        print(f"[filter] kept {len(filtered_ids)}/{len(ordered_scores)} high-signal tasks: {meta['pass_rate_buckets']}, tiers={meta['tiers']}", flush=True)
        print(f"[filter-ids] {json.dumps(filtered_ids)}", flush=True)

        out = Path("/tmp/filtered-tasks")
        out.mkdir(exist_ok=True)
        (out / "filtered_task_ids.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (out / "task_scores.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in ordered_scores), encoding="utf-8"
        )
        token = os.environ.get("HF_TOKEN", "")
        for path in out.iterdir():
            text = path.read_text(encoding="utf-8")
            if SECRET_PATTERN.search(text) or (len(token) > 8 and token in text):
                raise SystemExit("Possible secret in filtered task output; upload refused")
        api = HfApi()
        api.create_repo(opts.push_to, repo_type="dataset", private=True, exist_ok=True)
        if not api.dataset_info(opts.push_to).private:
            raise SystemExit("Filtered tasks dataset must remain private")
        commit = api.upload_folder(repo_id=opts.push_to, repo_type="dataset", folder_path=out,
                                   allow_patterns=["*.json", "*.jsonl"])
        print(f"[filter] saved privately to {opts.push_to}@{commit.oid}", flush=True)
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)
        stop_server(env_server)
