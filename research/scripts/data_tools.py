"""Pure data selection helpers, also embedded in standalone remote scripts."""
import hashlib
import json
import random


def category(row):
    if row.get("split") != "train":
        raise ValueError("Only train-split trajectories may enter SFT")
    if row.get("reward") != 1.0:
        return None
    if not isinstance(row.get("hit_error"), bool):
        raise ValueError("Missing official tool-error telemetry")
    return "recovery" if row["hit_error"] else "clean"


def mixed_rows(clean, recovery, clean_ratio, seed):
    if not 0 < clean_ratio < 1:
        raise ValueError("Mixture ratio must be strictly between 0 and 1")
    rng = random.Random(seed)
    clean, recovery = list(clean), list(recovery)
    rng.shuffle(clean)
    rng.shuffle(recovery)
    total = int(min(len(clean) / clean_ratio, len(recovery) / (1 - clean_ratio)))
    n_clean = round(total * clean_ratio)
    n_recovery = total - n_clean
    while n_clean > len(clean) or n_recovery > len(recovery):
        total -= 1
        n_clean = round(total * clean_ratio)
        n_recovery = total - n_clean
    # Interleave counts so every selected prefix stays close to the requested ratio.
    result, c, r = [], 0, 0
    for i in range(total):
        want_clean = round((i + 1) * clean_ratio) > c
        if want_clean and c < n_clean:
            result.append(clean[c]); c += 1
        else:
            result.append(recovery[r]); r += 1
    return result


def under_budget(rows, budget):
    result, used = [], 0
    for row in rows:
        n = row["assistant_tokens"]
        if used + n <= budget:
            result.append(row)
            used += n
    return result


def select_variants(rows, requested_budget, clean_ratio=0.5, seed=42, tolerance=0.05):
    pools = {"clean": [], "recovery": []}
    for row in rows:
        label = category(row)
        if label:
            if row.get("assistant_tokens", 0) <= 0:
                raise ValueError("Missing assistant token counts")
            pools[label].append(row)
    if not pools["clean"] or not pools["recovery"]:
        raise ValueError("Both successful trajectory categories are required; generate more data")
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    mixture = mixed_rows(pools["clean"], pools["recovery"], clean_ratio, seed)
    budget = min(requested_budget, *(sum(r["assistant_tokens"] for r in p) for p in [*pools.values(), mixture]))
    if budget <= 0:
        raise ValueError("Empty token budget")
    selected = {name: under_budget(pool, budget) for name, pool in pools.items()}
    # A prefix preserves the mixture ratio; arbitrary greedy skipping would distort it.
    combined, used = [], 0
    for row in mixture:
        if used + row["assistant_tokens"] > budget:
            break
        combined.append(row)
        used += row["assistant_tokens"]
    selected["combined"] = combined
    counts = {name: sum(r["assistant_tokens"] for r in pool) for name, pool in selected.items()}
    if min(counts.values()) <= 0 or (max(counts.values()) - min(counts.values())) / max(counts.values()) > tolerance:
        raise ValueError(f"Token budgets are not matched within tolerance: {counts}. Generate more traces or revise budget.")
    return selected, budget


def dataset_statistics(rows):
    clean = [r for r in rows if category(r) == "clean"]
    n = len(rows)
    tokens = sum(r["assistant_tokens"] for r in rows)
    lengths = sorted(r["total_tokens"] for r in rows)
    return {"trajectories": n, "assistant_tokens": tokens,
            "total_tokens": sum(lengths),
            "clean_count_share": len(clean) / n if n else None,
            "clean_assistant_token_share": sum(r["assistant_tokens"] for r in clean) / tokens if tokens else None,
            "mean_turns": sum(r["turns"] for r in rows) / n if n else None,
            "mean_length": sum(lengths) / n if n else None,
            "median_length": lengths[n // 2] if n else None,
            "max_length": max(lengths) if n else None}


def jsonl_write(path, rows):
    from pathlib import Path
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def file_digest(path):
    from pathlib import Path
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
