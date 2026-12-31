"""Appended to the verified official evaluation harness by build_remote.py.

Collects on-policy rollouts from a pinned pretrained GRPO checkpoint (e.g.
Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1) inside the official 2-tool
data_analysis_env, recording exact per-step python_errors for SWE-Lego
step-level error masking.
"""


class StepTrackingEnv:
    """Thin proxy around an OpenEnv client that records per-call python_errors deltas."""

    def __init__(self, inner):
        self._inner = inner
        self.step_errors = []

    def call_tool(self, tool_name, **kwargs):
        prev = None
        if tool_name == "run_python":
            try:
                prev = self._inner.state().python_errors
            except Exception:
                prev = None
        try:
            out = self._inner.call_tool(tool_name, **kwargs)
        except Exception:
            if tool_name == "run_python":
                self.step_errors.append(True)
            raise
        if tool_name == "run_python":
            err = False
            try:
                curr = self._inner.state().python_errors
                err = (curr > prev) if prev is not None else (curr > 0)
            except Exception:
                err = False
            self.step_errors.append(err)
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def collect_rollouts_main():
    from datasets import load_dataset
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="/models/base")
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--num-tasks", type=int, default=885)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--validation-tasks", type=int, default=32)
    p.add_argument("--push-to", required=True)
    opts = p.parse_args()

    chosen = build_train_split()
    if len(chosen) != 885 or split_sha256(chosen) != TRAIN_SPLIT_SHA256:
        raise SystemExit("Official 885-task training split changed")
    train_all = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION).to_list()
    eval_rows = load_dataset(DATASET_ID, split="eval", revision=DATASET_REVISION).to_list()
    test_rows = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION).to_list()
    reserved = {r["task_id"] for r in eval_rows + test_rows}
    chosen_ids = {r["task_id"] for r in chosen}
    if chosen_ids & reserved:
        raise SystemExit("Training task ID overlaps eval/test")
    eval_datasets = {r["kaggle_dataset"] for r in eval_rows + test_rows}
    candidates = [r for r in train_all if r["task_id"] not in chosen_ids | reserved and r["kaggle_dataset"] not in eval_datasets]
    random.Random(0).shuffle(candidates)
    validation = [r["task_id"] for r in candidates[:opts.validation_tasks]]

    rows = chosen[:opts.num_tasks]
    args = parse_args(["--models", opts.model, "--num-samples", str(opts.num_samples), "--print-samples", "0"])
    args.tokenizer = opts.tokenizer
    args.env_url, env_server = start_data_analysis_env(max_sessions=256)
    server = None
    try:
        ready = warm_tasks(args.env_url, "train", rows, len(rows))
        if len(ready) != len(rows):
            raise SystemExit("Some training tasks could not be warmed")
        tasks = [
            {"task_id": r["task_id"], "split": "train", "difficulty_tier": r["difficulty_tier"],
             "prompt": task_prompt("train", r)}
            for r in ready
        ]
        server, client = start_vllm(opts.model, args)
        successes, failures, crashes = [], 0, 0
        planned = tasks * opts.num_samples
        started = time.time()

        def run_one(idx_task):
            idx, task = idx_task
            tracker = {}

            def make_env():
                proxy = StepTrackingEnv(open_session(args.env_url))
                tracker["proxy"] = proxy
                return proxy

            ep = run_episode(client, opts.model, task, args, make_env=make_env)
            step_errors = list(tracker["proxy"].step_errors) if "proxy" in tracker else []
            return idx, task, ep, step_errors

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(run_one, item) for item in enumerate(planned)]
            for future in concurrent.futures.as_completed(futures):
                try:
                    i, task, ep, step_errors = future.result()
                except PromptMismatch:
                    raise
                except Exception:
                    crashes += 1
                    continue
                if ep["reward"] != 1.0:
                    failures += 1
                    continue
                messages = json.loads(redact(json.dumps(ep["messages"])))
                successes.append({
                    "trajectory_id": f"{task['task_id']}:{i}",
                    "task_id": task["task_id"],
                    "task_name": task["task_id"],
                    "split": "train",
                    "difficulty_tier": task["difficulty_tier"],
                    "messages": messages,
                    "tools": TOOLS,
                    "reward": 1.0,
                    "hit_error": bool(ep["hit_error"]),
                    "step_errors": step_errors,
                    "ended_by": ep["ended_by"],
                    "turns": ep["turns"],
                    "tool_calls": ep["tool_calls"],
                    "generated_tokens": sum(t for t, _ in ep["turn_stats"]),
                    "source": "pretrained_c_rollouts",
                    "producer_group": "C",
                    "producer_model_repo": opts.model_id,
                    "producer_model_revision": opts.model_revision,
                    "dataset_revision": DATASET_REVISION,
                    "chat_template_kwargs": {"enable_thinking": False},
                })

        clean_count = sum(not r["hit_error"] for r in successes)
        rec_count = sum(r["hit_error"] for r in successes)
        print(
            f"[collect] {len(successes)}/{len(planned)} succeeded "
            f"(clean={clean_count}, recovery={rec_count}, failed={failures}, crashes={crashes}) "
            f"in {(time.time() - started) / 60:.1f} min",
            flush=True,
        )
        if not successes:
            raise SystemExit("No successful rollouts collected")

        manifest = {
            "source": "pretrained_c_rollouts",
            "producer_group": "C",
            "producer_model_repo": opts.model_id,
            "producer_model_revision": opts.model_revision,
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "official_train_sha256": split_sha256(ready),
            "train_ids": sorted(r["task_id"] for r in ready),
            "validation_ids": sorted(validation),
            "tools": TOOLS,
        }
        out = Path("/tmp/collected-c-rollouts")
        out.mkdir(exist_ok=True)
        (out / "trajectories.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(successes, key=lambda r: r["trajectory_id"])),
            encoding="utf-8",
        )
        (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "collection_summary.json").write_text(json.dumps({
            "planned": len(planned), "successful": len(successes),
            "clean": clean_count, "recovery": rec_count,
            "unsuccessful": failures, "crashes": crashes,
            "duration_seconds": round(time.time() - started, 1),
            "model": opts.model_id, "revision": opts.model_revision,
        }, indent=2), encoding="utf-8")

        token = os.environ.get("HF_TOKEN", "")
        for path in out.iterdir():
            text = path.read_text(encoding="utf-8")
            if SECRET_PATTERN.search(text) or (len(token) > 8 and token in text):
                raise SystemExit("Possible secret in collected rollouts; upload refused")
        api = HfApi()
        api.create_repo(opts.push_to, repo_type="dataset", private=True, exist_ok=True)
        if not api.dataset_info(opts.push_to).private:
            raise SystemExit("Collected rollouts repository must remain private")
        commit = api.upload_folder(repo_id=opts.push_to, repo_type="dataset", folder_path=out,
                                   allow_patterns=["*.json", "*.jsonl"])
        print(f"[collect] saved privately to {opts.push_to}@{commit.oid}", flush=True)
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)
        stop_server(env_server)
