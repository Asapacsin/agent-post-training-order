"""Offline tests for reuse of already-generated trajectories."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "scripts"))
from grpo_rollout_data import completion_events, join_rollouts
import launch


def completion(code="print(1)", output="1", reward=1.0):
    return {"record_id": "sample", "task_id": "task", "split": "train", "reward": reward,
        "ended_by": "submit_answer", "completion": [
        {"role": "assistant", "tool_calls": [{"id": "call", "function": {
            "name": "run_python", "arguments": json.dumps({"code": code})}}]},
        {"role": "tool", "tool_call_id": "call", "content": output},
        {"role": "assistant", "tool_calls": [{"id": "answer", "function": {
            "name": "submit_answer", "arguments": '{"answer":"1"}'}}]}]}


def environment(error=False):
    return {"episode_id": "episode", "task_id": "task", "difficulty_tier": "easy",
        "prompt": [{"role": "user", "content": "Solve the training task"}],
        "events": [{"code": "print(1)", "output": "1"}],
        "hit_error": error, "telemetry_complete": True}


MANIFEST = {"train_ids": ["task"], "validation_ids": [], "tools": [],
    "producer_model_repo": "asapacsin/qwen3.5-2b-order-c-s42", "dataset_revision": "v1.1"}


class ReuseTests(unittest.TestCase):
    def test_clean_and_recovery_use_real_telemetry(self):
        for hit_error in (False, True):
            rows, rejected = join_rollouts([environment(hit_error)], [completion()], MANIFEST)
            self.assertEqual(rows[0]["hit_error"], hit_error)
            self.assertEqual(rows[0]["source"], "online_grpo_rollouts")
            self.assertEqual(rows[0]["messages"][0]["role"], "user")
            self.assertFalse(rejected)

    def test_unmatched_and_ambiguous_telemetry_not_guessed(self):
        rows, rejected = join_rollouts([], [completion()], MANIFEST)
        self.assertEqual(rows, [])
        self.assertIn("unmatched_error_telemetry", rejected)
        other = environment(True)
        other["episode_id"] = "other"
        rows, rejected = join_rollouts([environment(False), other], [completion()], MANIFEST)
        self.assertEqual(rows, [])
        self.assertIn("ambiguous_error_telemetry", rejected)

    def test_latest_snapshot_independent_of_thread_file_order(self):
        early = environment()
        early["events"] = []
        rows, _ = join_rollouts([environment(), early], [completion()], MANIFEST)
        self.assertEqual(len(rows), 1)

    def test_unsuccessful_and_incomplete_records_excluded(self):
        rows, rejected = join_rollouts([environment()], [completion(reward=0)], MANIFEST)
        self.assertEqual(rows, [])
        self.assertEqual(rejected["unsuccessful"], 1)
        broken = environment()
        broken["telemetry_complete"] = False
        rows, _ = join_rollouts([broken], [completion()], MANIFEST)
        self.assertEqual(rows, [])

    def test_tool_transcript_rejections(self):
        record = completion()
        record["completion"][0]["tool_calls"][0]["function"]["name"] = "unknown"
        rows, rejected = join_rollouts([environment()], [record], MANIFEST)
        self.assertEqual(rows, [])
        self.assertEqual(rejected["unsupported_tool_transcript"], 1)

    def test_nontraining_records_refused(self):
        record = completion()
        record["split"] = "eval"
        with self.assertRaises(ValueError):
            join_rollouts([environment()], [record], MANIFEST)

    def test_default_teacher_generation_disabled(self):
        from test_research import options
        with self.assertRaisesRegex(ValueError, "teacher generation is disabled"):
            launch.plan(options("teacher"))
        with self.assertRaisesRegex(ValueError, "teacher generation is disabled"):
            launch.plan(options("teacher-pilot"))

    def test_only_initial_c_captures_shared_data(self):
        from test_research import options
        cfg = launch.read_json(RESEARCH / "configs/experiments.json")
        cfg["pretrained_c"]["enabled"] = False
        orig_read = launch.read_json
        def fake_read(path, default=None):
            return cfg if Path(path).name == "experiments.json" else orig_read(path, default)
        with patch.object(launch, "locks", return_value={}), patch.object(launch, "read_json", side_effect=fake_read):
            c = launch.plan(options(group="C"))
            d = launch.plan(options(group="D"))
            self.assertIn("--rollouts-push-to", c["command"])
            self.assertNotIn("--rollouts-push-to", d["command"])
            self.assertEqual(c["additional_output_repos"][0]["type"], "dataset")

    def test_idless_qwen_tool_transcript_matches_sequentially(self):
        idless = {
            "record_id": "sample", "task_id": "task", "split": "train", "reward": 1.0,
            "ended_by": "submit_answer",
            "completion": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "run_python", "arguments": '{"code": "print(1)"}'}}]},
                {"role": "tool", "content": "1"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "submit_answer", "arguments": '{"answer": "1"}'}}]},
            ],
        }
        rows, rejected = join_rollouts([environment(True)], [idless], MANIFEST)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["hit_error"])
        self.assertFalse(rejected)

    def test_borderline_task_filtering_drops_zero_variance(self):
        import remote_filter_tasks
        scores = [{"task_id": f"t{i}", "solved": i} for i in range(5)]
        kept, summary = remote_filter_tasks.select_borderline_tasks(scores, num_samples=4)
        self.assertEqual([x["task_id"] for x in kept], ["t1", "t2", "t3"])
        self.assertEqual(summary, {"kept": 3, "dropped_zero": 1, "dropped_all": 1})

    def test_step_errors_propagated_without_breaking_rollout_key(self):
        env = environment(True)
        env["events"][0]["error"] = True
        rows, rejected = join_rollouts([env], [completion()], MANIFEST)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["step_errors"], [True])
        self.assertFalse(rejected)


if __name__ == "__main__":
    unittest.main()
