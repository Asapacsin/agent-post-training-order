import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "scripts"))
sys.path.insert(0, str(RESEARCH / "analysis"))
import build_remote
import data_tools
import launch
import analyze


def options(action="group", **kwargs):
    values = dict(action=action, username="Asapacsin", seed=42, group="C", groups=["C"],
                  launch=False, approved_max_usd=None, teacher_approved=False, smoke=False, timeout=None)
    return argparse.Namespace(**(values | kwargs))


def node(source, name):
    for item in ast.parse(source).body:
        if isinstance(item, (ast.FunctionDef, ast.ClassDef)) and item.name == name:
            return ast.dump(item, include_attributes=False)
    raise ValueError(name)


class SourceTests(unittest.TestCase):
    def test_official_source_pins(self):
        pins = json.loads((RESEARCH / "configs/provenance.json").read_text())
        for name in pins["normalized_source_sha256"]:
            build_remote.official(name)

    def test_all_remote_scripts_compile(self):
        for kind in ("async", "eval", "teacher", "teacher-pilot", "score-tasks", "collect-rollouts", "sft", "prepare"):
            path = build_remote.build(kind)
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
            self.assertTrue(source.startswith("# /// script"))
        prepare_src = build_remote.build("prepare").read_text(encoding="utf-8")
        self.assertNotIn("flash-linear-attention", prepare_src)

    def test_eval_agent_loop_unchanged(self):
        official = build_remote.official("scripts/unit5/evaluate_data.py")
        for kind in ("eval", "teacher", "teacher-pilot", "score-tasks", "collect-rollouts"):
            generated = build_remote.build(kind).read_text(encoding="utf-8")
            for name in ("run_episode", "start_data_analysis_env", "check_sandbox", "grade_in_env", "compare"):
                self.assertEqual(node(official, name), node(generated, name))

    def test_async_environment_and_reward_unchanged(self):
        original = build_remote.official("scripts/unit6/train_async_grpo_data.py")
        generated = build_remote.build("async").read_text(encoding="utf-8")
        for name in ("DataEnv", "correct_answer", "build_train_split", "check_sandbox", "push_private"):
            self.assertEqual(node(original, name), node(generated, name))
        self.assertIn("seed=args.seed", generated)
        self.assertIn("num_train_epochs=args.epochs", generated)

    def test_sft_assistant_mask_and_private_upload(self):
        source = build_remote.build("sft").read_text(encoding="utf-8")
        self.assertIn("build_manual_labels", source)
        self.assertIn("DataCollatorForSeq2Seq", source)
        self.assertIn("KLRegularizedSFTTrainer", source)
        self.assertIn('labels == -100', source)
        self.assertIn('save_strategy="no"', source)
        self.assertNotIn("peft_config=", source)

    def test_patch_rejects_drift(self):
        with self.assertRaises(ValueError):
            build_remote.replace_once("x x", "x", "y")


class LaunchTests(unittest.TestCase):
    def test_all_groups_represented(self):
        cfg = json.loads((RESEARCH / "configs/experiments.json").read_text())
        self.assertTrue(set("ABCDEFG").issubset(set(cfg["groups"])))
        self.assertIn("D_ema", cfg["groups"])
        with patch.object(launch, "locks", return_value={}):
            for group in "ABCDEFG":
                result = launch.plan(options(group=group))
                self.assertTrue("command" in result or "message" in result)

    def test_c_reuses_pretrained_soroush_and_collect_rollouts_plan(self):
        with patch.object(launch, "locks", return_value={}):
            c_plan = launch.plan(options(group="C"))
            self.assertIn("message", c_plan)
            self.assertIn("Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1", c_plan["message"])
            collect = launch.plan(options("collect-rollouts"))
        command = collect["command"]
        for flag, expected in (("--flavor", "a100-large"), ("--timeout", "2h"),
                               ("--model-id", "Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1"),
                               ("--model-revision", "b1c3a538b23266b1309521f430c900bdae4095fb"),
                               ("--num-tasks", "885"), ("--num-samples", "4")):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertEqual(collect["output_repo"], "Asapacsin/agent-order-raw")
        self.assertEqual(collect["max_usd"], 5)

    def test_score_tasks_plan(self):
        with patch.object(launch, "locks", return_value={}):
            spec = launch.plan(options("score-tasks"))
        command = spec["command"]
        for flag, expected in (("--flavor", "a100-large"), ("--timeout", "2h"),
                               ("--per-dataset", "12"), ("--num-samples", "4"),
                               ("--min-solved", "1"), ("--max-solved", "3")):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertEqual(spec["output_repo"], "Asapacsin/agent-order-filtered")
        self.assertEqual(spec["output_type"], "dataset")
        self.assertEqual(spec["max_usd"], 5)

    def test_evaluation_no_secret_and_same_job(self):
        with patch.object(launch, "locks", return_value={}):
            spec = launch.plan(options("evaluate"))
        command = spec["command"]
        self.assertNotIn("--secrets", command)
        self.assertIn("/models/mine", command)
        self.assertIn("Qwen/Qwen3.5-2B=/models/base", command)
        self.assertEqual(command[command.index("--num-samples") + 1], "8")
        self.assertIn("--dump-runs", command)
        self.assertEqual(spec["max_usd"], 5)

    def test_single_seed_plan_enforced(self):
        cfg = json.loads((RESEARCH / "configs/experiments.json").read_text())
        self.assertEqual(cfg["seeds"], [42])
        with patch.object(launch, "locks", return_value={}):
            spec = launch.plan(options(group="E", seed=42))
            self.assertIn("42", spec["command"])
            for seed in (43, 44):
                with self.assertRaisesRegex(ValueError, "seed 42 only"):
                    launch.plan(options(group="E", seed=seed))

    def test_shared_c_checkpoint_used_by_efg(self):
        with patch.object(launch, "locks", return_value={}):
            b_spec = launch.plan(options(group="B"))
            self.assertEqual(b_spec["command"][b_spec["command"].index("--epochs") + 1], "3")
            self.assertEqual(b_spec["command"][b_spec["command"].index("--kl-beta") + 1], "0.01")
            self.assertIn("--kl-anchor-reset", b_spec["command"])
            for group in "EFG":
                spec = launch.plan(options(group=group))
                self.assertEqual(spec["dependencies"][1]["repo_id"], "Sor0ush/qwen3.5-2b-async-grpo-filtered-ep1")
                self.assertEqual(spec["dependencies"][1]["revision"], "b1c3a538b23266b1309521f430c900bdae4095fb")
                self.assertNotIn("--num-tasks", spec["command"])
                self.assertEqual(spec["command"][spec["command"].index("--epochs") + 1], "1")
                self.assertEqual(spec["command"][spec["command"].index("--kl-beta") + 1], "0.0")
                self.assertNotIn("--kl-anchor-reset", spec["command"])

    def test_missing_prerequisite_blocks_launch(self):
        with patch.object(launch, "locks", return_value={}):
            with self.assertRaises(ValueError):
                launch.plan(options(group="E", launch=True))

    def test_preview_never_submits(self):
        with patch.object(launch.subprocess, "run") as process:
            with patch("builtins.print"):
                launch.submit(options(), {"command": ["hf", "jobs", "uv", "run"], "max_usd": 20})
            process.assert_not_called()

    def test_cost_approval_required(self):
        with patch.object(launch.subprocess, "run") as process:
            with patch("builtins.print"):
                with self.assertRaises(ValueError):
                    launch.submit(options(launch=True), {"command": [], "max_usd": 20})
            process.assert_not_called()

    def test_current_cli_parses_revision_mounts(self):
        from huggingface_hub.cli._cli_utils import parse_volumes
        volume = parse_volumes([launch.mount("asapacsin/model", "a" * 40, "/models/start")])[0]
        self.assertEqual(volume.revision, "a" * 40)
        self.assertTrue(volume.read_only)


def trajectory(i, recovery=False, reward=1.0):
    return {"trajectory_id": str(i), "task_id": str(i), "split": "train", "reward": reward,
            "hit_error": recovery, "assistant_tokens": 100, "total_tokens": 600, "turns": 3}


class DataTests(unittest.TestCase):
    def test_three_success_categories(self):
        self.assertEqual(data_tools.category(trajectory(1)), "clean")
        self.assertEqual(data_tools.category(trajectory(2, True)), "recovery")
        self.assertIsNone(data_tools.category(trajectory(3, reward=0)))

    def test_nontraining_data_refused(self):
        row = trajectory(1)
        row["split"] = "eval"
        with self.assertRaises(ValueError):
            data_tools.category(row)

    def test_mixture_and_matched_token_budgets(self):
        rows = [trajectory(i, i >= 20) for i in range(40)]
        variants, budget = data_tools.select_variants(rows, 1000)
        self.assertEqual(budget, 1000)
        for variant in variants.values():
            self.assertEqual(sum(r["assistant_tokens"] for r in variant), 1000)
        stats = data_tools.dataset_statistics(variants["combined"])
        self.assertEqual(stats["clean_count_share"], 0.5)

    def test_configurable_mixture(self):
        clean = [trajectory(i) for i in range(20)]
        recovery = [trajectory(i + 20, True) for i in range(20)]
        mixture = data_tools.mixed_rows(clean, recovery, 0.25, 42)
        self.assertAlmostEqual(sum(not r["hit_error"] for r in mixture) / len(mixture), 0.25, delta=0.03)

    def test_missing_recovery_data_refused(self):
        with self.assertRaises(ValueError):
            data_tools.select_variants([trajectory(i) for i in range(10)], 500)

    def test_per_task_cap_keeps_shortest_winning_traces(self):
        rows = [
            {"trajectory_id": f"easy-{i}", "task_id": "easy_task", "split": "train", "reward": 1.0,
             "hit_error": False, "assistant_tokens": 100 + i * 20, "total_tokens": 600, "turns": 2 + (i % 3)}
            for i in range(8)
        ] + [
            {"trajectory_id": "hard-0", "task_id": "hard_task", "split": "train", "reward": 1.0,
             "hit_error": False, "assistant_tokens": 250, "total_tokens": 900, "turns": 5}
        ]
        capped = data_tools.cap_per_task(rows, max_per_task=2)
        easy_kept = [r for r in capped if r["task_id"] == "easy_task"]
        hard_kept = [r for r in capped if r["task_id"] == "hard_task"]
        self.assertEqual(len(easy_kept), 2)
        self.assertEqual(len(hard_kept), 1)
        # Shortest turns (2) and smallest assistant_tokens kept first
        self.assertEqual([r["trajectory_id"] for r in easy_kept], ["easy-0", "easy-3"])

    def test_manual_step_level_error_masking(self):
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "run_python", "arguments": '{"code":"bad()"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "KeyError: 'x'"},
            {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "run_python", "arguments": '{"code":"good()"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "42"},
            {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "submit_answer", "arguments": '{"answer":"42"}'}}]},
        ]
        # Token layout: user(2), asst1(3), tool1(2), asst2(3), tool2(2), asst3(2)
        input_ids = list(range(10, 24))
        assistant_mask = [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1]
        labels, info = data_tools.build_manual_labels(input_ids, assistant_mask, messages, step_errors=[True, False])
        # Turn 1 (indices 2..5) must be masked out (-100); Turn 2 (7..10) and Turn 3 (12..14) must be trained.
        self.assertEqual(labels, [-100, -100, -100, -100, -100, -100, -100, 17, 18, 19, -100, -100, 22, 23])
        self.assertEqual(info["masked_error_turns"], 1)
        self.assertEqual(info["trained_tokens"], 5)
        self.assertEqual(info["error_assistant_indices"], [1])


class AnalysisTests(unittest.TestCase):
    def rows(self, reward):
        return [{"task_id": str(i // 2), "run": i, "tier": "easy", "reward": reward,
            "hit_error": False, "ended_by": "submit_answer", "turns": 2,
            "tool_calls": 2, "generated_tokens": 200} for i in range(8)]

    def test_paired_bootstrap_known_difference(self):
        result = analyze.paired(self.rows(0), self.rows(1), draws=100)
        self.assertEqual(result["gain"], 1)
        self.assertEqual(result["ci95_low"], 1)
        self.assertEqual(result["better"], 4)

    def test_missing_task_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            analyze.paired(self.rows(0), self.rows(1)[:-2], draws=100)

    def test_missing_planned_samples_refused(self):
        with self.assertRaises(ValueError):
            analyze.analyze({"A": self.rows(0)[:-1], "C": self.rows(1)}, samples=2)

    def test_no_errors_recovery_is_unknown(self):
        result = analyze.metrics(self.rows(1))
        self.assertIsNone(result["conditional_recovery_rate"])
        self.assertEqual(result["generated_tokens_per_episode"], 200)

    def test_json_log_parsing(self):
        rows = self.rows(1)
        keys = list(rows[0])
        payload = {"model": "C", "keys": keys, "runs": [[r[k] for k in keys] for r in rows]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic-test-only.log"
            path.write_text("[runs] " + json.dumps(payload) + "\n")
            self.assertEqual(analyze.load_runs(path)["C"], rows)


if __name__ == "__main__":
    unittest.main()
