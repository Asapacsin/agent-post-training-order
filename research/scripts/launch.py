"""Preview by default; submit a detached HF Job only with explicit cost approval."""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from build_remote import build, official, ROOT, RESEARCH

DEFAULT_USER = "Asapacsin"
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def hf_cmd():
    return [sys.executable, "-m", "huggingface_hub.cli.hf"]


def locks():
    return read_json(RESEARCH / "state/artifacts.json", {})


def key(artifact, seed):
    return artifact if artifact in ("raw", "prepared", "filtered") else f"{artifact}-s{seed}"


def repo_id(artifact, user, seed):
    if artifact in ("raw", "prepared", "filtered"):
        return f"{user}/agent-order-{artifact}"
    slug = artifact.lower().replace("_", "-")
    return f"{user}/qwen3.5-2b-order-{slug}-s{seed}"


def locked(artifact, seed, user, required=False):
    cfg = read_json(RESEARCH / "configs/experiments.json")
    pc = cfg.get("pretrained_c") or {}
    if artifact == "C" and pc.get("enabled", False):
        return {"repo_id": pc["repo_id"], "revision": pc["revision"], "type": "model", "pretrained": True}
    value = locks().get(key(artifact, seed))
    if value:
        if value["repo_id"].lower() != repo_id(artifact, user, seed).lower():
            raise ValueError("Artifact namespace mismatch")
        return value
    if required:
        raise ValueError(f"Freeze prerequisite {artifact} first; no retraining is automatic")
    return {"repo_id": repo_id(artifact, user, seed), "revision": "FREEZE_REQUIRED"}


def mount(repo, revision, target, dataset=False):
    kind = "datasets" if dataset else "models"
    return f"hf://{kind}/{repo}@{revision}:{target}:ro"


def hours(timeout):
    m = re.fullmatch(r"([0-9]+)([smhd])", timeout)
    if not m or int(m[1]) <= 0:
        raise ValueError("Timeout must be a positive integer and s/m/h/d suffix")
    return int(m[1]) * {"s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}[m[2]]


def plan(opts):
    cfg = read_json(RESEARCH / "configs/experiments.json")
    prices = read_json(RESEARCH / "configs/prices.json")
    user, seed = opts.username, opts.seed
    if seed not in cfg["seeds"]:
        raise ValueError("This experiment plan uses seed 42 only")
    base_volume = mount(cfg["base_model"], cfg["base_revision"], "/models/base")
    volumes, flags, dependencies = [base_volume], [], []
    output, artifact, gpu_count = None, None, 1
    additional_outputs = []
    if opts.action == "group":
        group = opts.group
        if group == "A":
            return {"message": "A has no training stage. Use evaluate --groups A C for a paired job."}
        artifact = group
        if opts.smoke and group != "C":
            raise ValueError("The prepared short smoke path is for group C")
        if group == "C" and not opts.smoke and (cfg.get("pretrained_c") or {}).get("enabled", False):
            pc = cfg["pretrained_c"]
            return {"message": f"Reusing pinned pretrained C: {pc['repo_id']}@{pc['revision']}. Run collect-rollouts to gather its on-policy SFT traces."}
        existing = locks().get(key(group, seed))
        if existing and not opts.smoke:
            return {"message": f"Reusing frozen {key(group, seed)}: {existing['repo_id']}@{existing['revision']}"}
        output = repo_id(group, user, seed) + ("-smoke" if opts.smoke else "")
        if group in ("C", "D", "D_ema"):
            spec = cfg["grpo"]
            kind, flavor, gpu_count = "async", spec["flavor"], 2
            timeout = "20m" if opts.smoke else spec["timeout"]
            starting = "/models/base"
            if group in ("D", "D_ema"):
                dependency = locked("B", seed, user, opts.launch)
                dependencies.append(dependency)
                volumes.append(mount(dependency["repo_id"], dependency["revision"], "/models/start"))
                starting = "/models/start"
            flags = ["--model", starting, "--num-tasks", str(8 if opts.smoke else spec["num_tasks"]),
                "--time-budget-min", str(5 if opts.smoke else spec["time_budget_min"]),
                "--num-generations", str(spec["num_generations"]), "--token-budget", str(spec["token_budget"]),
                "--max-concurrent-rollouts", str(spec["max_concurrent_rollouts"]),
                "--max-staleness", str(spec["max_staleness"]), "--learning-rate", str(spec["learning_rate"]),
                "--seed", str(seed), "--epochs", str(spec["epochs"]),
                "--gradient-accumulation-steps", str(spec["gradient_accumulation_steps"]),
                "--max-completion-length", str(spec["max_completion_length"]), "--push-to", output]
            if group == "D_ema":
                flags += [
                    "--kl-beta", str(spec.get("ema_kl_beta", 0.001)),
                    "--ema-alpha", str(spec.get("ema_alpha", 0.99)),
                    "--kl-top-k", str(spec.get("ema_kl_top_k", 32)),
                ]
            if cfg.get("task_filtering", {}).get("enabled", False) and not opts.smoke:
                filtered = locked("filtered", seed, user, opts.launch)
                dependencies.append(filtered)
                volumes.append(mount(filtered["repo_id"], filtered["revision"], "/data/filtered", True))
                flags += ["--filtered-tasks", "/data/filtered/filtered_task_ids.json"]
            if group == "C" and not opts.smoke:
                raw_repo = repo_id("raw", user, seed)
                flags += ["--rollouts-push-to", raw_repo]
                additional_outputs.append({"repo_id": raw_repo, "type": "dataset"})
            if spec["max_tool_calling_iterations"] != 9:
                raise ValueError("The official harness fixes 9 tool rounds plus a final model turn")
        else:
            spec = cfg["sft"]
            kind, flavor, timeout = "sft", spec["flavor"], spec["timeout"]
            data = locked("prepared", seed, user, opts.launch)
            dependencies.append(data)
            volumes.append(mount(data["repo_id"], data["revision"], "/data/sft", True))
            starting = "/models/base"
            if group in ("E", "F", "G"):
                dependency = locked("C", seed, user, opts.launch)
                dependencies.append(dependency)
                volumes.append(mount(dependency["repo_id"], dependency["revision"], "/models/start"))
                starting = "/models/start"
            variant = {"B": "combined", "E": "clean", "F": "recovery", "G": "combined"}[group]
            sft_epochs = spec.get("pure_sft_epochs", spec["epochs"]) if group == "B" else spec["epochs"]
            kl_beta = spec.get("pure_sft_kl_beta", 0.01) if group == "B" else spec.get("post_grpo_kl_beta", 0.0)
            flags = ["--model", starting, "--variant", variant, "--push-to", output,
                "--seed", str(seed), "--epochs", str(sft_epochs), "--learning-rate", str(spec["learning_rate"]),
                "--max-length", str(spec["max_length"]), "--gradient-accumulation-steps", str(spec["gradient_accumulation_steps"]),
                "--kl-beta", str(kl_beta)]
            if kl_beta > 0 and spec.get("kl_anchor_reset", True):
                flags.append("--kl-anchor-reset")
    elif opts.action == "evaluate":
        spec = cfg["evaluation"]
        kind, flavor, timeout = "eval", spec["flavor"], spec["timeout"]
        groups = list(dict.fromkeys(opts.groups))
        # The base model always comes first; one trained model gets the portal's exact name.
        models = ["Qwen/Qwen3.5-2B=/models/base"]
        trained = [g for g in groups if g != "A"]
        for group in trained:
            item = locked(group, seed, user, opts.launch)
            dependencies.append(item)
            target = "/models/mine" if len(trained) == 1 else f"/models/{group}"
            volumes.append(mount(item["repo_id"], item["revision"], target))
            models.append(target)
        if not trained:
            raise ValueError("Choose at least one trained group for paired evaluation")
        if len(trained) > 2:
            timeout = "4h"
        flags = ["--models", *models, "--tokenizer", "/models/base", "--num-samples", str(spec["num_samples"]),
            "--temperature", str(spec["temperature"]), "--max-turns", str(spec["max_turns"]),
            "--max-tokens", str(spec["max_tokens"]), "--max-tool-output", str(spec["max_tool_output"]),
            "--concurrency", str(spec["concurrency"]), "--max-model-len", str(spec["max_model_len"]),
            "--print-samples", "0", "--dump-runs"]
    elif opts.action in ("teacher", "teacher-pilot"):
        spec = cfg["teacher"]
        if not spec.get("enabled", False):
            raise ValueError("Separate teacher generation is disabled: reuse the captured Group C rollouts")
        kind, flavor, timeout = opts.action, spec["flavor"], "30m" if opts.action == "teacher-pilot" else spec["timeout"]
        volumes.append(mount(spec["model"], spec["revision"], "/models/teacher"))
        flags = ["--teacher", "/models/teacher", "--teacher-id", spec["model"], "--teacher-revision", spec["revision"],
            "--num-tasks", str(spec["pilot_tasks"] if opts.action == "teacher-pilot" else spec["num_tasks"]),
            "--num-samples", str(2 if opts.action == "teacher-pilot" else spec["num_samples"]),
            "--validation-tasks", str(spec["validation_tasks"])]
        if opts.action == "teacher-pilot":
            flags.append("--pilot")
        else:
            artifact = "raw"
            output = repo_id(artifact, user, seed)
            flags += ["--push-to", output]
    elif opts.action == "collect-rollouts":
        pc = cfg.get("pretrained_c") or {}
        if not pc.get("enabled", False):
            raise ValueError("collect-rollouts requires pretrained_c.enabled = true")
        kind = "collect-rollouts"
        flavor = pc["rollout_flavor"]
        timeout = pc["rollout_timeout"]
        c_dep = {"repo_id": pc["repo_id"], "revision": pc["revision"], "type": "model", "pretrained": True}
        dependencies.append(c_dep)
        volumes.append(mount(pc["repo_id"], pc["revision"], "/models/c"))
        artifact = "raw"
        output = repo_id(artifact, user, seed)
        flags = ["--model", "/models/c", "--tokenizer", "/models/base",
            "--model-id", pc["repo_id"], "--model-revision", pc["revision"],
            "--num-tasks", str(pc["rollout_num_tasks"]), "--num-samples", str(pc["rollout_num_samples"]),
            "--push-to", output]
    elif opts.action == "score-tasks":
        spec = cfg["task_filtering"]
        kind, flavor, timeout = "score-tasks", spec["flavor"], spec["timeout"]
        artifact = "filtered"
        output = repo_id(artifact, user, seed)
        # Score frozen Group B when present so D filters zero-variance tasks for B itself.
        b_lock = locks().get(key("B", seed))
        score_model = "/models/base"
        if b_lock:
            dependencies.append(b_lock)
            volumes.append(mount(b_lock["repo_id"], b_lock["revision"], "/models/start"))
            score_model = "/models/start"
        flags = ["--model", score_model, "--tokenizer", "/models/base",
            "--per-dataset", str(spec["per_dataset"]),
            "--num-samples", str(spec["num_samples"]), "--min-solved", str(spec["min_solved"]),
            "--max-solved", str(spec["max_solved"]), "--push-to", output]
    elif opts.action == "prepare":
        spec = cfg["sft"]
        kind, flavor, timeout, gpu_count = "prepare", "cpu-upgrade", "1h", 0
        data = locked("raw", seed, user, opts.launch)
        dependencies.append(data)
        volumes.append(mount(data["repo_id"], data["revision"], "/data/raw", True))
        artifact = "prepared"
        output = repo_id(artifact, user, seed)
        flags = ["--push-to", output, "--assistant-token-budget", str(spec["assistant_token_budget"]),
            "--clean-ratio", str(spec["clean_ratio"]), "--seed", str(seed),
            "--max-length", str(spec["max_length"]), "--budget-tolerance", str(spec["budget_tolerance"]),
            "--max-per-task", str(spec.get("max_per_task", 2))]
        if spec.get("mask_error_turns", True):
            flags.append("--mask-error-turns")
    else:
        raise ValueError(opts.action)
    timeout = opts.timeout or timeout
    if opts.action == "group" and opts.group in ("C", "D", "D_ema"):
        minutes = float(flags[flags.index("--time-budget-min") + 1])
        if minutes + 15 > hours(timeout) * 60:
            raise ValueError("Allow at least 15 minutes after training for startup/save/upload; lengthen job timeout")
    script = build(kind)
    command = [*hf_cmd(), "jobs", "uv", "run", "--detach", "--quiet", "--flavor", flavor, "--timeout", timeout,
               "--attempts", "1", "--scheduling-timeout", "30m"]
    if output:
        command += ["--secrets", "HF_TOKEN"]
    for volume in volumes:
        command += ["--volume", volume]
    command += [str(script), *flags]
    max_cost = math.ceil(hours(timeout) * 60) / 60 * prices["hourly_usd"][flavor]
    return {"action": opts.action, "group": getattr(opts, "group", None), "seed": seed, "artifact": artifact,
        "evaluation_groups": getattr(opts, "groups", None) if opts.action == "evaluate" else None,
        "additional_output_repos": additional_outputs,
        "output_repo": output, "output_type": "dataset" if artifact in ("raw", "prepared", "filtered") else "model",
        "flavor": flavor, "gpu_count": gpu_count, "timeout": timeout, "max_usd": round(max_cost, 4),
        "dependencies": dependencies, "command": command,
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((RESEARCH / "configs/experiments.json").read_bytes()).hexdigest()}


def safe_text(text):
    from huggingface_hub import get_token
    token = get_token()
    if token:
        text = text.replace(token, "<REDACTED>")
    return SECRET.sub("<REDACTED>", text)


def submit(opts, spec):
    if "message" in spec:
        print(spec["message"])
        return
    print(json.dumps({k: v for k, v in spec.items() if k != "command"}, indent=2))
    print("\nPowerShell command:\n& " + " ".join("'" + s.replace("'", "''") + "'" for s in spec["command"]))
    print("\nPreview only." if not opts.launch else "\nSubmitting one detached remote job.")
    if not opts.launch:
        return
    if opts.approved_max_usd is None or opts.approved_max_usd < spec["max_usd"]:
        raise ValueError(f"Explicit --approved-max-usd of at least {spec['max_usd']:.2f} required")
    if opts.action == "teacher" and not opts.teacher_approved:
        raise ValueError("Inspect teacher-pilot evidence and confirm model/data rights with --teacher-approved")
    from huggingface_hub import HfApi
    api = HfApi()
    who = api.whoami()["name"]
    if who != opts.username:
        raise ValueError(f"Authenticated user {who} differs from requested namespace")
    if spec["output_repo"] and api.repo_exists(spec["output_repo"], repo_type=spec["output_type"]):
        raise ValueError("Output repository already exists: freeze/reuse it, or choose a new experiment namespace; overwrite refused")
    for item in spec.get("additional_output_repos", []):
        if api.repo_exists(item["repo_id"], repo_type=item["type"]):
            raise ValueError("Captured rollout destination exists; reuse it rather than overwriting")
    jobs_file = RESEARCH / "state/jobs.json"
    jobs = read_json(jobs_file, [])
    if spec["output_repo"] and any(
        j["output_repo"] and j["output_repo"].lower() == spec["output_repo"].lower()
        and j.get("status") not in ("ERROR", "FAILED", "CANCELED")
        for j in jobs
    ):
        raise ValueError("This training/data stage was already submitted; inspect its job before retrying")
    result = subprocess.run(spec["command"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(safe_text(result.stderr or result.stdout))
    ids = [line.strip() for line in result.stdout.splitlines() if re.fullmatch(r"[a-f0-9]{24}", line.strip())]
    if len(ids) != 1:
        # Preserve safe launch output for recovery; never automatically resubmit an ambiguous launch.
        save_json(RESEARCH / "state/ambiguous-launch.json", {"created": timestamp(), "stdout": safe_text(result.stdout), "plan": spec})
        raise RuntimeError("Submission returned an unexpected ID format. Inspect state/ambiguous-launch.json and hf jobs ps -a before retrying.")
    record = {**spec, "job_id": ids[0], "submitted_at": timestamp(), "status": "submitted", "approved_max_usd": opts.approved_max_usd}
    jobs.append(record)
    save_json(jobs_file, jobs)
    print(f"Job {ids[0]}: https://huggingface.co/jobs/{who}/{ids[0]}")


def freeze(opts):
    from huggingface_hub import HfApi, hf_hub_download
    artifact, seed, user = opts.artifact, opts.seed, opts.username
    repo = repo_id(artifact, user, seed)
    dataset = artifact in ("raw", "prepared", "filtered")
    api = HfApi()
    jobs = read_json(RESEARCH / "state/jobs.json", [])
    submitted = [j for j in jobs if j.get("output_repo") == repo or any(v["repo_id"] == repo for v in j.get("additional_output_repos", []))]
    if submitted:
        status = api.inspect_job(job_id=submitted[-1]["job_id"]).status.stage
        if status != "COMPLETED":
            raise ValueError(f"Artifact job is {status}; only completed stages can be frozen")
    info = api.dataset_info(repo) if dataset else api.model_info(repo, files_metadata=True)
    if not info.private:
        raise ValueError("Research artifacts must be private until publication is approved")
    if not dataset:
        config_path = hf_hub_download(repo, "config.json", revision=info.sha)
        model_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if model_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
            raise ValueError("Full checkpoint architecture differs from the certificate base model")
        files = [s.rfilename for s in info.siblings]
        if "config.json" not in files or not any(re.fullmatch(r"model.*\.safetensors", f) for f in files):
            raise ValueError("A full-weight root checkpoint is required, not an adapter")
        if any(Path(f).suffix in (".py", ".bin", ".pt", ".pkl", ".pickle") for f in files):
            raise ValueError("Unexpected code/pickle file: review before freezing")
        size = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
        if size > 12_000_000_000:
            raise ValueError("Certificate checkpoint exceeds 12GB")
    state = locks()
    name = key(artifact, seed)
    value = {"repo_id": repo, "revision": info.sha, "type": "dataset" if dataset else "model", "frozen_at": timestamp()}
    if name in state and state[name]["revision"] != info.sha:
        raise ValueError("Frozen artifact changed: create a new experiment rather than moving a shared checkpoint")
    state[name] = value
    save_json(RESEARCH / "state/artifacts.json", state)
    print(json.dumps(value, indent=2))


def monitor(opts):
    hf = hf_cmd()
    if not opts.job_id:
        subprocess.run([*hf, "jobs", "ps", "-a"], check=True)
        return
    inspected = subprocess.run([*hf, "jobs", "inspect", opts.job_id, "--json"], capture_output=True, text=True, encoding="utf-8", check=True)
    info = json.loads(inspected.stdout)
    if isinstance(info, list):
        info = info[0]
    status = {k: info.get(k) for k in ("id", "status", "created_at", "started_at", "finished_at")}
    print(safe_text(json.dumps(status, indent=2)))
    jobs_path = RESEARCH / "state/jobs.json"
    jobs = read_json(jobs_path, [])
    for job in jobs:
        if job["job_id"] == opts.job_id:
            job["observed_status"] = status
            job["status"] = (info.get("status") or {}).get("stage", "unknown")
            job["last_checked"] = timestamp()
            durations = info.get("durations") or {}
            seconds = durations.get("running_secs")
            if seconds is None and info.get("started_at") and info.get("finished_at"):
                start = dt.datetime.fromisoformat(info["started_at"].replace("Z", "+00:00"))
                end = dt.datetime.fromisoformat(info["finished_at"].replace("Z", "+00:00"))
                seconds = (end - start).total_seconds()
            if seconds is not None:
                rate = read_json(RESEARCH / "configs/prices.json")["hourly_usd"][job["flavor"]]
                job["runtime_seconds_observed"] = seconds
                job["gpu_hours_estimated"] = seconds / 3600 * job["gpu_count"]
                job["runtime_cost_usd_estimated"] = math.ceil(seconds / 60) / 60 * rate
                job["actual_billed_usd"] = None
                job["billing_note"] = "Runtime estimate; reconcile with HF invoice, including billable startup"
    save_json(jobs_path, jobs)
    args = [*hf, "jobs", "logs", opts.job_id]
    if opts.follow:
        args.append("--follow")
    out = RESEARCH / "results" / f"{opts.job_id}.log"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as saved:
        child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for line in child.stdout:
            clean = safe_text(line)
            print(clean, end="")
            saved.write(clean)
        if child.wait():
            raise RuntimeError("Log retrieval failed; saved partial redacted output")
    comparisons = [line for line in out.read_text(encoding="utf-8").splitlines() if line.startswith("[compare]")]
    out.with_suffix(".compare.txt").write_text("\n".join(comparisons) + "\n", encoding="utf-8")
    print(f"Saved redacted logs: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("group", "evaluate", "teacher", "teacher-pilot", "score-tasks", "collect-rollouts", "prepare", "freeze", "monitor"):
        item = sub.add_parser(name)
        item.add_argument("--username", default=DEFAULT_USER)
        item.add_argument("--seed", type=int, choices=read_json(RESEARCH / "configs/experiments.json")["seeds"], default=42)
        if name not in ("freeze", "monitor"):
            item.add_argument("--launch", action="store_true")
            item.add_argument("--approved-max-usd", type=float)
            item.add_argument("--timeout")
            item.add_argument("--teacher-approved", action="store_true")
            item.add_argument("--smoke", action="store_true")
        if name == "group":
            item.add_argument("--group", choices=[*list("ABCDEFG"), "D_ema"], required=True)
        if name == "evaluate":
            item.add_argument("--groups", nargs="+", choices=[*list("ABCDEFG"), "D_ema"], default=["C"])
        if name == "freeze":
            item.add_argument("--artifact", choices=[*list("BCDEFG"), "D_ema", "raw", "prepared", "filtered"], required=True)
        if name == "monitor":
            item.add_argument("--job-id")
            item.add_argument("--follow", action="store_true")
    opts = p.parse_args()
    try:
        if opts.action == "freeze":
            freeze(opts)
        elif opts.action == "monitor":
            monitor(opts)
        else:
            submit(opts, plan(opts))
    except Exception as exc:
        print(f"ERROR: {safe_text(str(exc))}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
