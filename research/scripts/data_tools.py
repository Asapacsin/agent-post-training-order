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


def normalize_tool_call_arguments(messages):
    """Ensure tool_calls[].function.arguments are dicts (mappings) for Qwen3.5 Jinja templates."""
    normalized = []
    for msg in messages:
        msg_copy = dict(msg)
        if msg_copy.get("role") == "assistant" and msg_copy.get("tool_calls"):
            new_calls = []
            for call in msg_copy["tool_calls"]:
                call_copy = dict(call)
                fn = dict(call_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("Tool call arguments must decode to a JSON object")
                fn["arguments"] = args
                call_copy["function"] = fn
                new_calls.append(call_copy)
            msg_copy["tool_calls"] = new_calls
        normalized.append(msg_copy)
    return normalized


def assistant_spans(mask):
    """Return contiguous (start, end) spans of 1s in assistant_masks."""
    spans = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def error_assistant_indices(messages, step_errors=None):
    """Identify assistant message indices whose executed run_python call hit a real error."""
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    has_ids = any(m.get("tool_call_id") for m in tool_msgs)
    outputs_by_id = {m["tool_call_id"]: m.get("content", "") for m in tool_msgs if m.get("tool_call_id")} if has_ids else {}
    bad = set()
    py_idx = 0
    for msg_idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if has_ids:
            for call in calls:
                fn = call.get("function") or {}
                if fn.get("name") == "run_python" and call.get("id") in outputs_by_id:
                    out = outputs_by_id[call["id"]]
                    is_err = (bool(step_errors[py_idx]) if step_errors is not None and py_idx < len(step_errors) else False) or str(out).startswith("(tool error:")
                    if is_err:
                        bad.add(msg_idx)
                    py_idx += 1
        else:
            # Match immediately following role="tool" messages in order.
            j = msg_idx + 1
            for call in calls:
                if j >= len(messages) or messages[j].get("role") != "tool":
                    break
                fn = call.get("function") or {}
                out = messages[j].get("content", "")
                j += 1
                if fn.get("name") == "run_python":
                    is_err = (bool(step_errors[py_idx]) if step_errors is not None and py_idx < len(step_errors) else False) or str(out).startswith("(tool error:")
                    if is_err:
                        bad.add(msg_idx)
                    py_idx += 1
    return bad


def build_manual_labels(input_ids, assistant_mask, messages, step_errors=None, mask_error_turns=True):
    """Build exact manual SFT labels: -100 on all non-assistant tokens and (optionally)
    on assistant turns that caused a real tool error (SWE-Lego step-level error masking).
    """
    if assistant_mask is None or len(assistant_mask) != len(input_ids):
        raise ValueError("Assistant mask missing or length mismatch")
    assistant_msg_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    spans = assistant_spans(assistant_mask)
    if len(spans) != len(assistant_msg_indices):
        raise ValueError(f"Assistant mask spans ({len(spans)}) != assistant messages ({len(assistant_msg_indices)})")
    bad = error_assistant_indices(messages, step_errors) if mask_error_turns else set()
    labels = [-100] * len(input_ids)
    for msg_idx, (start, end) in zip(assistant_msg_indices, spans):
        if msg_idx not in bad:
            labels[start:end] = input_ids[start:end]
    # Fail-closed verification: zero non-assistant tokens may ever receive loss.
    if any(labels[i] != -100 for i, m in enumerate(assistant_mask) if not m):
        raise ValueError("Non-assistant token unmasked in manual labels")
    trained = sum(x != -100 for x in labels)
    if not 0 < trained < len(input_ids):
        raise ValueError("Manual labels have zero trained tokens or cover all context")
    return labels, {
        "trained_tokens": trained,
        "total_assistant_turns": len(assistant_msg_indices),
        "masked_error_turns": len(bad),
        "error_assistant_indices": sorted(bad),
    }


def cap_per_task(rows, max_per_task):
    """Keep at most max_per_task winning traces per task_id, preferring shortest/cleanest."""
    if max_per_task is None:
        return list(rows)
    if max_per_task < 1:
        raise ValueError("max_per_task must be >= 1")
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    capped = []
    for task_id in sorted(by_task):
        group = sorted(by_task[task_id], key=lambda r: (r.get("turns", 0), r["assistant_tokens"], str(r.get("trajectory_id", ""))))
        capped.extend(group[:max_per_task])
    return capped


def select_variants(rows, requested_budget, clean_ratio=0.5, seed=42, tolerance=0.05, max_per_task=None):
    pools = {"clean": [], "recovery": []}
    for row in rows:
        label = category(row)
        if label:
            if row.get("assistant_tokens", 0) <= 0:
                raise ValueError("Missing assistant token counts")
            pools[label].append(row)
    if not pools["clean"] or not pools["recovery"]:
        raise ValueError("Both successful trajectory categories are required; generate more data")
    if max_per_task is not None:
        for name in pools:
            pools[name] = cap_per_task(pools[name], max_per_task)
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
