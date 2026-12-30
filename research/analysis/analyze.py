"""Analyze actual [runs] logs; synthetic fixtures are used only by the tests.

Bootstrap tasks within a job. Across-seed summaries describe training variance;
they never pool individual episodes as independent training replications.
"""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import random
import statistics


def load_runs(path):
    models = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "[runs] " not in line:
            continue
        payload = json.loads(line.split("[runs] ", 1)[1])
        models[payload["model"]].extend(dict(zip(payload["keys"], row)) for row in payload["runs"])
    if not models:
        raise ValueError(f"No [runs] JSON in {path}; evaluate with --dump-runs")
    for name, rows in models.items():
        ids = [(r["task_id"], r["run"]) for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate records for {name}; do not concatenate repeated log downloads")
    return dict(models)


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def per_task(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task_id"]].append(float(row["reward"]))
    return {task: statistics.mean(rewards) for task, rewards in tasks.items()}


def paired(a, b, draws=5000, seed=0):
    aa, bb = per_task(a), per_task(b)
    if set(aa) != set(bb):
        raise ValueError("Paired evaluation requires identical planned task IDs")
    diffs = [bb[t] - aa[t] for t in sorted(aa)]
    if not diffs:
        raise ValueError("No paired tasks")
    rng = random.Random(seed)
    bootstrap = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return {"gain": statistics.mean(diffs), "ci95_low": bootstrap[int(0.025 * draws)],
        "ci95_high": bootstrap[min(int(0.975 * draws), draws - 1)],
        "tasks": len(diffs), "better": sum(d > 0 for d in diffs),
        "worse": sum(d < 0 for d in diffs), "tied": sum(d == 0 for d in diffs),
        "bootstrap_unit": "task", "bootstrap_draws": draws}


def metrics(rows):
    successes = [r for r in rows if r["reward"] == 1.0]
    with_errors = [r for r in rows if r["hit_error"] and r["ended_by"] != "failed"]
    tiers = sorted({r["tier"] for r in rows})
    n = len(rows)
    return {"runs": n, "tasks": len(per_task(rows)), "mean_reward": mean(r["reward"] for r in rows),
        "success_rate": len(successes) / n,
        "tool_error_episode_rate": len(with_errors) / n,
        "official_hit_error_episode_rate": sum(r["hit_error"] for r in rows) / n,
        "conditional_recovery_rate": mean(r["reward"] == 1.0 for r in with_errors),
        "average_turns": mean(r["turns"] for r in rows),
        "average_turns_successful": mean(r["turns"] for r in successes),
        "tool_calls_per_episode": mean(r["tool_calls"] for r in rows),
        "generated_tokens_per_episode": mean(r["generated_tokens"] for r in rows) if all("generated_tokens" in r for r in rows) else None,
        "submit_answer_rate": sum(r["ended_by"] == "submit_answer" for r in rows) / n,
        "out_of_turns_rate": sum(r["ended_by"] == "out_of_turns" for r in rows) / n,
        "failed_rate": sum(r["ended_by"] == "failed" for r in rows) / n,
        "by_difficulty": {tier: mean(r["reward"] for r in rows if r["tier"] == tier) for tier in tiers}}


def analyze(models, samples=8):
    for name, rows in models.items():
        counts = defaultdict(int)
        for row in rows:
            counts[row["task_id"]] += 1
        if any(n != samples for n in counts.values()):
            raise ValueError(f"Incomplete evaluation for {name}: expected {samples} planned runs per task")
    comparisons = []
    for a, b in itertools.combinations(models, 2):
        comparisons.append({"a": a, "b": b, **paired(models[a], models[b])})
    return {"models": {name: metrics(rows) for name, rows in models.items()}, "comparisons": comparisons}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, nargs="+")
    p.add_argument("--manifest", type=Path, help="List of {path, seed, models: {log_name: group}}; paths relative to manifest")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("research/analysis/generated"))
    args = p.parse_args()
    if bool(args.logs) == bool(args.manifest):
        p.error("Provide exactly one of --logs or --manifest")
    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in entries:
            entry["path"] = args.manifest.parent / entry["path"]
    else:
        entries = [{"path": path, "seed": None, "models": {}} for path in args.logs]
    args.output.mkdir(parents=True, exist_ok=True)
    jobs, comparison_rows, metrics_rows, raw_rows = [], [], [], []
    for entry in entries:
        models = load_runs(entry["path"])
        # Group labels are supplied by an explicit manifest rather than guessed across jobs.
        renamed = {entry.get("models", {}).get(name, name): rows for name, rows in models.items()}
        if len(renamed) != len(models):
            raise ValueError("Manifest maps multiple models to the same group")
        report = analyze(renamed, args.samples)
        report.update(log=str(entry["path"]), seed=entry.get("seed"))
        jobs.append(report)
        for name, rows in renamed.items():
            for row in rows:
                raw_rows.append({"job": str(entry["path"]), "seed": entry.get("seed"), "model": name, **row})
        for name, result in report["models"].items():
            metrics_rows.append({"job": str(entry["path"]), "seed": entry.get("seed"), "model": name,
                **{k: v for k, v in result.items() if k != "by_difficulty"},
                **{f"reward_{k}": result["by_difficulty"].get(k) for k in ("easy", "medium", "hard")}})
        for row in report["comparisons"]:
            comparison_rows.append({"job": str(entry["path"]), "seed": entry.get("seed"), **row})
    grouped = defaultdict(list)
    for row in comparison_rows:
        if row["seed"] is not None:
            grouped[(row["a"], row["b"])].append(row)
    across = []
    for (a, b), rows in grouped.items():
        seeds = [r["seed"] for r in rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError("Repeated seed for a comparison; choose one preregistered evaluation per seed")
        gains = [r["gain"] for r in rows]
        across.append({"a": a, "b": b, "training_seeds": len(seeds), "seeds": seeds,
            "mean_gain": mean(gains), "sd_gain_across_seeds": statistics.stdev(gains) if len(gains) > 1 else None,
            "note": "Descriptive training-seed variation; within-job task intervals do not establish training-method significance"})
    (args.output / "results.json").write_text(json.dumps({"jobs": jobs, "across_seeds": across}, indent=2), encoding="utf-8")
    write_csv(args.output / "runs.csv", raw_rows)
    write_csv(args.output / "metrics.csv", metrics_rows)
    write_csv(args.output / "comparisons.csv", comparison_rows)
    write_csv(args.output / "across_seeds.csv", across)
    lines = ["| Job | Seed | Comparison | Gain | Task bootstrap 95% CI | Better / Worse / Tied |", "|---|---:|---|---:|---|---|"]
    for row in comparison_rows:
        lines.append(f"| {Path(row['job']).stem} | {row['seed']} | {row['b']} − {row['a']} | {row['gain']:+.4f} | [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | {row['better']} / {row['worse']} / {row['tied']} |")
    (args.output / "comparison-table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if comparison_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
        fig, axis = plt.subplots(figsize=(7, max(2.5, 0.32 * len(comparison_rows))))
        labels = []
        for i, row in enumerate(comparison_rows):
            axis.errorbar(row["gain"], i,
                xerr=[[row["gain"] - row["ci95_low"]], [row["ci95_high"] - row["gain"]]],
                fmt="o", capsize=3, color="#245a81")
            labels.append(f"{row['b']} − {row['a']} (seed {row['seed']})")
        axis.axvline(0, color="0.5", linestyle="--", linewidth=0.8)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Paired mean reward difference (task bootstrap 95% interval)")
        axis.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ("svg", "pdf", "png"):
            fig.savefig(args.output / f"paired-gains.{extension}", dpi=300)
        plt.close(fig)
    print(f"Wrote analysis of {len(jobs)} actual evaluation logs to {args.output}")


if __name__ == "__main__":
    main()
