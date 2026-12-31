"""Capture/join already-generated GRPO trajectories without another model call.

Pure helpers are unit-testable without TRL, CUDA or OpenEnv. Capture fragments
are embedded in the standalone async job by build_remote.py.
"""
import hashlib
import json


def rollout_key(task_id, events):
    canonical = [{"code": e["code"], "output": e["output"]} for e in events]
    return hashlib.sha256(json.dumps([task_id, canonical], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def completion_events(messages):
    """Match executed Python tool calls, including the exact observation seen.

    Supports both tool_call_id-keyed transcripts and sequential (ID-less)
    transcripts emitted by Qwen/TRL chat templates. Final unexecuted tool calls
    have no result and are omitted. Unknown tools, malformed arguments and
    ambiguous tool-result IDs are rejected.
    """
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    has_ids = any(m.get("tool_call_id") for m in tool_msgs)
    if has_ids:
        outputs = {}
        for message in tool_msgs:
            call_id = message.get("tool_call_id")
            if not call_id or call_id in outputs:
                raise ValueError("Missing or duplicate tool result ID")
            outputs[call_id] = message.get("content", "")
        events = []
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name, arguments = function.get("name"), function.get("arguments")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if name not in ("run_python", "submit_answer") or not isinstance(arguments, dict):
                    raise ValueError("Unsupported or malformed tool call")
                if name == "run_python" and call.get("id") in outputs:
                    events.append({"code": str(arguments.get("code", "")), "output": outputs[call["id"]]})
        return events

    # Sequential fallback when TRL/Qwen omits tool_call_id and call.id.
    events = []
    pending = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            pending = []
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name, arguments = function.get("name"), function.get("arguments")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if name not in ("run_python", "submit_answer") or not isinstance(arguments, dict):
                    raise ValueError("Unsupported or malformed tool call")
                pending.append((name, arguments))
        elif role == "tool":
            if not pending:
                raise ValueError("Unmatched tool output")
            name, arguments = pending.pop(0)
            if name == "run_python":
                events.append({"code": str(arguments.get("code", "")), "output": message.get("content", "")})
    return events


def join_rollouts(environment_rows, completion_rows, split_manifest):
    latest = {}
    for record in environment_rows:
        previous = latest.get(record["episode_id"])
        if previous is None or len(record["events"]) >= len(previous["events"]):
            latest[record["episode_id"]] = record
    telemetry = {}
    ambiguous = set()
    for record in latest.values():
        if not record["telemetry_complete"]:
            continue
        fingerprint = rollout_key(record["task_id"], record["events"])
        if fingerprint in telemetry and telemetry[fingerprint]["hit_error"] != record["hit_error"]:
            ambiguous.add(fingerprint)
        telemetry[fingerprint] = record
    allowed = set(split_manifest["train_ids"])
    validation = set(split_manifest.get("validation_ids", []))
    output, rejected = [], {}
    for record in completion_rows:
        reason = None
        if record["split"] != "train" or record["task_id"] not in allowed or record["task_id"] in validation:
            raise ValueError("Captured trajectory is outside permitted training tasks")
        if record["reward"] != 1.0:
            reason = "unsuccessful"
        else:
            try:
                events = completion_events(record["completion"])
                fingerprint = rollout_key(record["task_id"], events)
            except (ValueError, TypeError):
                reason = "unsupported_tool_transcript"
            if reason is None:
                trace = telemetry.get(fingerprint)
                if fingerprint in ambiguous:
                    reason = "ambiguous_error_telemetry"
                elif trace is None:
                    reason = "unmatched_error_telemetry"
                else:
                    output.append({
                        "trajectory_id": record["record_id"], "task_id": record["task_id"],
                        "task_name": record["task_id"], "split": "train", "reward": 1.0,
                        "hit_error": trace["hit_error"],
                        "step_errors": [bool(e.get("error", False)) for e in trace["events"]],
                        "messages": trace["prompt"] + record["completion"],
                        "tools": split_manifest["tools"], "ended_by": record["ended_by"],
                        "difficulty_tier": trace["difficulty_tier"],
                        "turns": sum(m.get("role") == "assistant" for m in record["completion"]),
                        "tool_calls": sum(len(m.get("tool_calls") or []) for m in record["completion"] if m.get("role") == "assistant"),
                        "source": "online_grpo_rollouts", "producer_group": "C",
                        "producer_model_repo": split_manifest["producer_model_repo"],
                        "producer_model_revision": split_manifest.get("producer_model_revision"),
                        "behavior_policy": "mixture of policy versions during asynchronous training; not final-checkpoint sampling",
                        "dataset_revision": split_manifest["dataset_revision"],
                        "chat_template_kwargs": {"enable_thinking": False},
                    })
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
    return output, rejected
