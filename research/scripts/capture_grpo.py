"""Embedded in the async script. Never prints trajectories or credentials."""
from functools import wraps
import uuid

CAPTURE_ROOT_VARIABLE = "AGENT_ORDER_CAPTURE_ROOT"


def capture_append(kind, value):
    directory = os.environ.get(CAPTURE_ROOT_VARIABLE)
    if not directory:
        return
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f"{kind}-{os.getpid()}-{threading.get_ident()}.jsonl"
    # One file per process/thread avoids concurrent writes; content remains root-only.
    payload = json.dumps(value, ensure_ascii=False)
    token = os.environ.get("HF_TOKEN", "")
    if SECRET_PATTERN.search(payload) or (len(token) > 8 and token in payload):
        raise RuntimeError("Possible secret in captured trajectory; capture refused")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(payload + "\n")


class RecordingDataEnv(DataEnv):
    @wraps(DataEnv.reset)
    def reset(self, **row):
        result = super().reset(**row)
        self._capture = {"episode_id": uuid.uuid4().hex, "task_id": row["task_id"],
            "prompt": row["prompt"], "difficulty_tier": row["difficulty_tier"],
            "events": [], "hit_error": bool(self.lost), "telemetry_complete": True}
        capture_append("environment", self._capture)
        return result

    @wraps(DataEnv.run_python)
    def run_python(self, code):
        prev_errors = None
        if self.client is not None:
            try:
                prev_errors = self.client.state().python_errors
            except Exception:
                prev_errors = None
        output = super().run_python(code)
        record = self._capture
        step_error = False
        if output.startswith("(tool error:"):
            step_error = True
        elif self.client is not None:
            try:
                curr_errors = self.client.state().python_errors
                step_error = (curr_errors > prev_errors) if prev_errors is not None else (curr_errors > 0)
            except Exception:
                record["telemetry_complete"] = False
        else:
            record["telemetry_complete"] = False
        record["events"].append({"code": str(code), "output": output, "error": step_error})
        if step_error:
            record["hit_error"] = True
        capture_append("environment", record)
        return output


def record_correct_answer(completions, split, task_id, **kwargs):
    # Keep official reward calculation unchanged, then capture its existing outputs.
    rewards = correct_answer(completions, split, task_id, **kwargs)
    if os.environ.get(CAPTURE_ROOT_VARIABLE):
        for messages, problem_set, identifier, reward in zip(completions, split, task_id, rewards):
            _, ended_by = episode_answer(messages)
            capture_append("completion", {"record_id": uuid.uuid4().hex,
                "task_id": identifier, "split": problem_set, "reward": reward,
                "ended_by": ended_by, "completion": messages})
    return rewards


def start_rollout_capture(args, rows):
    if not args.rollouts_push_to:
        return
    root = Path(args.output_dir).parent / "agent-order-captured-rollouts"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ[CAPTURE_ROOT_VARIABLE] = str(root)
    # Validation is selected later during CPU preparation from unused train rows.
    manifest = {"source": "online_grpo_rollouts", "producer_group": "C",
        "producer_model_repo": args.push_to, "producer_model_revision": None,
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "official_train_sha256": split_sha256(rows),
        "train_ids": [r["task_id"] for r in rows], "validation_ids": [], "tools": TOOLS,
        "validation_source": "reserved from unused permitted train rows during preparation",
        "behavior_policy": "online asynchronous training policy mixture"}
    (root / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def warm_tasks_with_backoff(url, split, rows, want, workers=3):
    """Warm tasks politely with backoff on transient HF 429 rate limits."""
    def starts(row):
        error = None
        for delay in (2, 5, 15, 30, 60):
            try:
                client = open_session(url, 300)
                try:
                    start_task(client, split, row["task_id"], task_prompt(split, row))
                    return True
                finally:
                    client.close()
            except PromptMismatch:
                raise
            except Exception as e:
                error = e
                time.sleep(delay if "429" in str(e) else 1)
        print(f"[data] skipping {row['task_id']}: {type(error).__name__}: {str(error)[:200]}", flush=True)
        return False

    ready, start = [], 0
    while len(ready) < want and start < len(rows):
        batch = rows[start : start + (want - len(ready)) + 8]
        start += len(batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            ok = list(pool.map(starts, batch))
        ready += [r for r, good in zip(batch, ok) if good][: want - len(ready)]
    return ready


def push_captured_rollouts(args):
    if not args.rollouts_push_to:
        return
    from huggingface_hub import HfApi
    root = Path(os.environ[CAPTURE_ROOT_VARIABLE])
    # Compact per-turn environment snapshots to one final record per episode before upload.
    latest_env = {}
    raw_env_files = sorted(root.glob("environment-*.jsonl"))
    for path in raw_env_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            prev = latest_env.get(rec["episode_id"])
            if prev is None or len(rec["events"]) >= len(prev["events"]):
                latest_env[rec["episode_id"]] = rec
    if raw_env_files:
        compacted = root / "environment-compacted.jsonl"
        compacted.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in latest_env.values()),
            encoding="utf-8",
        )
        for path in raw_env_files:
            if path != compacted:
                path.unlink()
    api = HfApi()
    manifest_path = root / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["producer_model_revision"] = api.model_info(args.push_to).sha
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    token = os.environ.get("HF_TOKEN", "")
    for path in root.iterdir():
        text = path.read_text(encoding="utf-8")
        if SECRET_PATTERN.search(text) or (len(token) > 8 and token in text):
            raise SystemExit("Possible secret in captured data; upload refused")
    api.create_repo(args.rollouts_push_to, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(args.rollouts_push_to).private:
        raise SystemExit("Captured trajectory repository must remain private")
    commit = api.upload_folder(repo_id=args.rollouts_push_to, repo_type="dataset", folder_path=root,
                               allow_patterns=["*.json", "*.jsonl"])
    print(f"[rollouts] Reused training trajectories saved privately to {args.rollouts_push_to}@{commit.oid}", flush=True)
