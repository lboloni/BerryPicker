"""Unit tests of the VLM proprioception (src/_experimental/_2026_12_08_vlm_proprioception):
the answer parsing, the units, the context and the prompts P0 and P1, the fake backend, the
uncertainty measures, the copy check and the example selection. No model and no network are
needed; data/ holds the documented P0 system message and the Qwen answers of VLM_norris_01."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from visual_proprioception.transfer.transfer_data import kshot_rows
from _experimental._2026_12_08_vlm_proprioception.vlm_backends import (
    CostNotConfirmed, MeanBackend, NullBackend, check_cost, estimate)
from _experimental._2026_12_08_vlm_proprioception.vlm_context import (
    ParseFailure, build_context, context_markdown, fallback_estimate, normalized_answer, parse_answer, system_text, to_normalized, to_physical)
from _experimental._2026_12_08_vlm_proprioception.vlm_selection import select_examples, stand_in_scores
from _experimental._2026_12_08_vlm_proprioception.vlm_uncertainty import (
    copy_check, field_metrics, mean_predictor_nll, reading_metrics)

DATA = Path(__file__).parent / "data"
# the AL5D at L2 as Config gives it: the defaults of robot_levels, then the run
EXPRUNS = Path(__file__).resolve().parents[4] / "data/expruns/robot_levels"
AL5D_L2 = {**yaml.safe_load(open(EXPRUNS / "_defaults_robot_levels.yaml")),
           **yaml.safe_load(open(EXPRUNS / "al5d_real_L2.yaml"))}
AL5D_FIELDS = ["height", "distance", "heading", "wrist_angle", "wrist_rotation", "gripper"]

ROBOT = {"robot_name": "level_vector", "JOINTS": ["height", "heading"],
         "POS_MIN": {"height": 1.0, "heading": -90.0}, "POS_MAX": {"height": 5.0, "heading": 90.0},
         "UNITS": {"height": "in", "heading": "deg"}}
FIELDS = ["height", "heading"]


class ParseAnswerTests(unittest.TestCase):
    def test_value_and_sigma_after_reasoning(self):
        text = 'The arm points {left}. Answer: {"height": {"value": 2.5, "sigma": 0.5}, "heading": {"value": -10, "sigma": 4}}'
        values, sigmas = parse_answer(text, FIELDS)
        self.assertEqual(values, {"height": 2.5, "heading": -10.0})
        self.assertEqual(sigmas, {"height": 0.5, "heading": 4.0})

    def test_last_complete_object_wins(self):
        text = ('{"height": {"value": 1, "sigma": 1}, "heading": {"value": 0, "sigma": 1}} revised: '
                '{"height": {"value": 3, "sigma": 1}, "heading": {"value": 5, "sigma": 1}}')
        self.assertEqual(parse_answer(text, FIELDS)[0], {"height": 3.0, "heading": 5.0})

    def test_bare_numbers_get_nan_sigma(self):
        values, sigmas = parse_answer('{"height": 2, "heading": 7}', FIELDS)
        self.assertEqual(values, {"height": 2.0, "heading": 7.0})
        self.assertTrue(math.isnan(sigmas["height"]))

    def test_missing_field_fails(self):
        with self.assertRaises(ParseFailure):
            parse_answer('{"height": {"value": 2, "sigma": 1}}', FIELDS)

    def test_non_numeric_value_fails(self):
        with self.assertRaises(ParseFailure):
            parse_answer('{"height": {"value": "high", "sigma": 1}, "heading": 0}', FIELDS)


class UnitsTests(unittest.TestCase):
    def test_round_trip(self):
        values = to_physical(ROBOT, [0.25, 0.5])
        self.assertEqual(values, {"height": 2.0, "heading": 0.0})
        np.testing.assert_allclose(to_normalized(ROBOT, values), [0.25, 0.5])


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.exp = {"prompt": "al5d-real_L2.md", "prompt_version": "P0"}

    def test_ranges_come_from_the_examples(self):
        images = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
        context = build_context(self.exp, ROBOT, images, torch.tensor([[0.25, 0.0], [0.75, 1.0]]))
        self.assertIn("height (in): seen in the examples from 2.00 to 4.00", context["system"])
        self.assertEqual(len(context["examples"]), 2)
        self.assertEqual(json.loads(context["examples"][0][1]), {"height": 2.0, "heading": -90.0})

    def test_no_examples_gives_the_limits(self):
        context = build_context(self.exp, ROBOT, torch.zeros(0, 3, 8, 8, dtype=torch.uint8), torch.zeros(0, 2))
        self.assertIn("heading (deg): its range is -90.00 to 90.00", context["system"])
        self.assertEqual(context["examples"], [])


class PromptTests(unittest.TestCase):
    # the examples of VLM_szenes_01 (random, seed 0), as written in the prompt
    SZENES_EXAMPLES = [
        {"height": 4.39, "distance": 8.81, "heading": 12.46, "wrist_angle": -32.1, "wrist_rotation": 82.0, "gripper": 39.35},
        {"height": 3.01, "distance": 5.14, "heading": -5.24, "wrist_angle": -37.13, "wrist_rotation": 79.38, "gripper": 73.56},
        {"height": 4.39, "distance": 8.81, "heading": -32.54, "wrist_angle": -32.1, "wrist_rotation": 82.0, "gripper": 39.35},
        {"height": 1.38, "distance": 4.86, "heading": -30.47, "wrist_angle": -25.62, "wrist_rotation": 72.8, "gripper": 12.74},
        {"height": 1.04, "distance": 6.52, "heading": -76.37, "wrist_angle": -38.25, "wrist_rotation": 67.93, "gripper": 49.7}]

    def test_p0_is_the_documented_szenes_prompt(self):
        expected = (DATA / "P0_system_VLM_szenes_01.txt").read_text().strip()
        text = system_text({"prompt": "al5d-real_L2.md", "prompt_version": "P0"}, AL5D_L2, self.SZENES_EXAMPLES)
        self.assertEqual(text, expected)

    def test_p1_gives_the_robot_ranges_and_the_task(self):
        exp = {"prompt": "al5d-real_L2.md", "prompt_version": "P1"}
        text = system_text(exp, AL5D_L2, self.SZENES_EXAMPLES)
        self.assertIn("- height (in): its range on this robot is 0.96 to 5.00; the examples cover only part of it", text)
        self.assertIn("- heading (deg): its range on this robot is -90.37 to 89.88", text)
        self.assertIn("You are first shown 5 labelled examples", text)
        self.assertIn("The new image is never one of the examples.", text)
        self.assertIn("with exactly these keys: " + ", ".join(AL5D_FIELDS) + ".", text)
        self.assertNotIn("seen in the examples", text)
        self.assertNotIn("{", text.split("For every key")[0])   # every placeholder is filled
        context = build_context(exp, AL5D_L2, torch.zeros(1, 3, 8, 8, dtype=torch.uint8), torch.full((1, 6), 0.5))
        self.assertEqual(context["query_text"], "The new image, to estimate:")
        self.assertTrue(context["final_text"].startswith("Write the line for each field"))

    def test_parse_after_the_comparison_lines(self):
        lines = [f"{field}: below: Example 2 (3.01), above: Example 1 (4.39); the new image is halfway, "
                 f"because the arm is raised; estimate 3.7." for field in AL5D_FIELDS]
        answer = {field: {"value": 3.7, "sigma": 0.4} for field in AL5D_FIELDS}
        values, sigmas = parse_answer("\n".join(lines) + "\n" + json.dumps(answer), AL5D_FIELDS)
        self.assertEqual(values, {field: 3.7 for field in AL5D_FIELDS})
        self.assertEqual(sigmas["gripper"], 0.4)

    def test_context_markdown_has_placeholders_not_images(self):
        exp = {"prompt": "al5d-real_L2.md", "prompt_version": "P1"}
        context = build_context(exp, AL5D_L2, torch.zeros(2, 3, 8, 8, dtype=torch.uint8), torch.full((2, 6), 0.5))
        text = context_markdown(context, [17, 42], [["llama-server", "-m", "model.gguf", "--reasoning", "off"]])
        self.assertIn("[image: training frame 42]", text)
        self.assertIn("[query image]", text)
        self.assertIn("llama-server -m model.gguf --reasoning off", text)
        self.assertIn(context["system"], text)
        self.assertNotIn("PNG", text)


class CopyCheckTests(unittest.TestCase):
    def test_qwen_p0_on_norris_copies(self):
        """The Qwen answers of VLM_norris_01 (P0, random seed 0, 481 test frames) copy an example,
        as written in the prompt, in all 481 answers, with 4 distinct answers. (The first count,
        479, compared with the unrounded examples in normalized units: the 2-decimal rounding of
        the prompt exceeds 0.001 of the 4-inch height range.)"""
        examples = pd.read_csv(DATA / "qwen_P0_VLM_norris_01_examples.csv")[AL5D_FIELDS].to_numpy()
        example_values = [to_physical(AL5D_L2, row.tolist()) for row in examples]
        answers = [parse_answer(json.loads(line)["texts"][-1], AL5D_FIELDS)
                   for line in open(DATA / "qwen_P0_VLM_norris_01_calls.jsonl")]
        result = copy_check([a[0] for a in answers], [a[1] for a in answers], example_values, AL5D_FIELDS)
        self.assertEqual(result["answers"], 481)
        self.assertEqual(result["copies"], 481)
        self.assertEqual(result["distinct_answers"], 4)
        self.assertEqual(sum(result["copied_examples"].values()), 481)

    def test_no_copy(self):
        examples = [{"height": 1.0, "heading": 0.0}, {"height": 3.0, "heading": 50.0}]
        values = [{"height": 1.0, "heading": 20.0}, {"height": 2.0, "heading": 25.0}, {"height": 3.004, "heading": 50.0}]
        sigmas = [{"height": 0.5, "heading": 5.0}] * 3
        result = copy_check(values, sigmas, examples, FIELDS)
        self.assertEqual(result["copies"], 1)
        self.assertEqual(result["copied_examples"], {1: 0, 2: 1})
        self.assertAlmostEqual(result["field_copy_rate"]["height"], 2 / 3)
        self.assertAlmostEqual(result["field_copy_rate"]["heading"], 1 / 3)
        self.assertEqual(result["sigma_spread"], 1)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        # three clusters of image features, normalized
        centers = rng.normal(size=(3, 16))
        features = np.concatenate([center + 0.1 * rng.normal(size=(40, 16)) for center in centers])
        self.features = features / np.linalg.norm(features, axis=1, keepdims=True)
        self.targets = rng.random((120, 4))

    def test_kmedoids_reads_no_label(self):
        selection = select_examples("kmedoids", 5, 0, features=self.features, targets=np.full((120, 4), np.nan))
        self.assertEqual(len(set(selection.tolist())), 5)

    def test_kmedoids_covers_the_clusters(self):
        clusters = {row // 40 for row in select_examples("kmedoids", 3, 0, features=self.features).tolist()}
        self.assertEqual(clusters, {0, 1, 2})

    def test_seeds(self):
        for method in ["random", "kmedoids", "pose_spread"]:
            a = select_examples(method, 5, 0, features=self.features, targets=self.targets).tolist()
            b = select_examples(method, 5, 0, features=self.features, targets=self.targets).tolist()
            c = select_examples(method, 5, 1, features=self.features, targets=self.targets).tolist()
            self.assertEqual(a, b, method)
            self.assertNotEqual(sorted(a), sorted(c), method)

    def test_random_is_kshot_rows(self):
        self.assertEqual(select_examples("random", 5, 0, features=self.features).tolist(),
                         kshot_rows(120, 5, 0).tolist())

    def test_fixed_frame_is_kept(self):
        for seed in range(3):
            self.assertIn(77, select_examples("kmedoids", 6, seed, features=self.features, fixed=[77]).tolist())

    def test_only_training_rows(self):
        """The examples are rows of the training set: no test frame can be chosen"""
        for method in ["random", "kmedoids", "pose_spread"]:
            rows = select_examples(method, 5, 2, features=self.features, targets=self.targets).tolist()
            self.assertTrue(all(0 <= row < 120 for row in rows), method)

    def test_stand_in_scores(self):
        selection = [0, 40, 80]
        scores = stand_in_scores(selection, self.features, self.targets, self.features, self.targets)
        self.assertLessEqual(scores["oracle"], scores["copy"])
        self.assertEqual(scores["distinct_values"], 3.0)


class FakeBackendTests(unittest.TestCase):
    def test_reproduces_the_mean_predictor(self):
        targets = torch.tensor([[0.25, 0.0], [0.75, 1.0], [0.5, 0.5]])
        context = build_context({"prompt": "al5d-real_L2.md", "prompt_version": "P0"}, ROBOT,
                                torch.zeros(3, 3, 8, 8, dtype=torch.uint8), targets)
        values, sigmas, texts = estimate(MeanBackend({}), context, b"")
        np.testing.assert_allclose(to_normalized(ROBOT, values), targets.mean(0).numpy(), atol=1e-6)
        self.assertAlmostEqual(sigmas["heading"], float(np.std([-90.0, 90.0, 0.0])), places=4)


class ExplainedTests(unittest.TestCase):
    """Prompt P2 and the fallback (_2026_12_17_explained_proprioception)"""
    EXP = {"prompt": "al5d-real_L2.md", "prompt_version": "P2", "fallback": "median",
           "description": "_2026_12_17_explained_proprioception/descriptions/al5d-real_L2_H.md"}
    TARGETS = torch.tensor([[0.25, 0.0], [0.75, 1.0], [0.5, 0.2]])
    NULL = '{"height": {"value": null, "sigma": null}, "heading": {"value": 45, "sigma": 18}}'

    def test_p2_prompt(self):
        images, targets = torch.zeros(1, 3, 8, 8, dtype=torch.uint8), torch.full((1, 6), 0.5)
        text = build_context(self.EXP, AL5D_L2, images, targets)["system"]
        self.assertIn("a thin silver tube with yellow cables", text)
        self.assertIn("- height (in): its range on this robot is 0.96 to 5.00", text)
        self.assertNotIn("{", text.split("For every key")[0])   # every placeholder is filled
        short = build_context({**self.EXP, "description": None}, AL5D_L2, images, targets)["system"]
        self.assertIn("from the side and", short)
        self.assertNotIn("silver tube", short)

    def test_null_only_with_allow_null(self):
        values, sigmas = parse_answer(self.NULL, FIELDS, allow_null=True)
        self.assertEqual(values, {"height": None, "heading": 45.0})
        self.assertEqual(sigmas, {"height": None, "heading": 18.0})
        self.assertIsNone(parse_answer('{"height": null, "heading": 3}', FIELDS, allow_null=True)[0]["height"])
        with self.assertRaises(ParseFailure):
            parse_answer(self.NULL, FIELDS)
        with self.assertRaises(ParseFailure):   # a missing value is not a null
            parse_answer('{"height": {"sigma": 1}, "heading": 3}', FIELDS, allow_null=True)

    def test_fallback_fills_only_the_null_fields(self):
        answer = parse_answer(self.NULL, FIELDS, allow_null=True)
        prediction, sigma, fell_back = normalized_answer(ROBOT, *answer, fallback_estimate(self.EXP, self.TARGETS.numpy()))
        np.testing.assert_allclose(prediction, [0.5, 0.75])
        np.testing.assert_allclose(sigma, [np.std([0.25, 0.75, 0.5]), 0.1], rtol=1e-6)
        self.assertEqual(fell_back, [True, False])

    def test_middle_reads_no_label(self):
        value, sigma = fallback_estimate({"fallback": "middle"}, np.full((3, 2), np.nan))
        np.testing.assert_allclose(value, 0.5)
        np.testing.assert_allclose(sigma, 1 / math.sqrt(12))

    def test_null_backend_reproduces_the_median_predictor(self):
        context = build_context(self.EXP, ROBOT, torch.zeros(3, 3, 8, 8, dtype=torch.uint8), self.TARGETS)
        values, sigmas, texts = estimate(NullBackend({}), context, b"")
        self.assertEqual(len(texts), 1)   # null is an answer: it is not asked again
        prediction, _, fell_back = normalized_answer(ROBOT, values, sigmas, fallback_estimate(self.EXP, self.TARGETS.numpy()))
        np.testing.assert_allclose(prediction, np.median(self.TARGETS.numpy(), axis=0))
        self.assertEqual(fell_back, [True, True])

    def test_reading_metrics_use_the_answered_frames(self):
        truth = np.array([0.0, 0.5, 1.0, 0.9])
        metrics = reading_metrics(np.array([0.0, 0.5, 1.0, 0.5]), truth, np.array([False, False, False, True]), 0.5)
        self.assertEqual(metrics["fallback_rate"], 0.25)
        self.assertEqual(metrics["rmse_answered"], 0.0)
        self.assertAlmostEqual(metrics["correlation_answered"], 1.0)
        self.assertAlmostEqual(metrics["rmse_fallback_on_answered"], math.sqrt(0.5 / 3))
        self.assertTrue(math.isnan(reading_metrics(truth, truth, np.full(4, True), 0.5)["rmse_answered"]))

    def test_copy_check_with_null(self):
        examples = [{"height": 1.0, "heading": 0.0}]
        values = [{"height": None, "heading": 0.0}, {"height": 1.0, "heading": 0.0}, {"height": None, "heading": 0.0}]
        sigmas = [{"height": None, "heading": 5.0}, {"height": 1.0, "heading": 5.0}, {"height": None, "heading": 5.0}]
        result = copy_check(values, sigmas, examples, FIELDS)
        self.assertEqual(result["copies"], 1)
        self.assertEqual(result["field_copy_rate"], {"height": 1.0, "heading": 1.0})
        self.assertEqual(result["distinct_answers"], 2)
        self.assertEqual(result["sigma_spread"], 2)


class CostTests(unittest.TestCase):
    def test_paid_backend_is_capped(self):
        exp = {"backend": "claude_api", "max_paid_queries": 10, "confirm_cost": False}
        check_cost(exp, 10)
        with self.assertRaises(CostNotConfirmed):
            check_cost(exp, 97)

    def test_confirmed_or_free_backends_pass(self):
        check_cost({"backend": "claude_api", "max_paid_queries": 10, "confirm_cost": True}, 500)
        check_cost({"backend": "local", "max_paid_queries": 10, "confirm_cost": False}, 500)


class UncertaintyTests(unittest.TestCase):
    def test_perfect_prediction(self):
        truth = np.linspace(0, 1, 11)
        metrics = field_metrics(truth, np.full(11, 0.1), truth)
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["correlation"], 1.0)
        self.assertEqual(metrics["coverage_1sigma"], 1.0)

    def test_coverage_counts_errors_within_sigma(self):
        truth = np.zeros(4)
        prediction = np.array([0.05, -0.05, 0.15, 0.3])
        metrics = field_metrics(prediction, np.full(4, 0.1), truth)
        self.assertEqual(metrics["coverage_1sigma"], 0.5)
        self.assertEqual(metrics["coverage_2sigma"], 0.75)

    def test_mean_predictor_nll(self):
        train, truth = np.array([0.0, 1.0]), np.array([0.5])
        expected = 0.5 * math.log(2 * math.pi * 0.25)
        self.assertAlmostEqual(mean_predictor_nll(train, truth), expected)


class GoNoGoTests(unittest.TestCase):
    """The user's go/no-go rule on a fake flow: two fields, the training mean at 0.25."""

    def write(self, root, condition, seed, rmse, correlation, copy_rate):
        stage = root / "vlm_proprioception" / f"vlm_{condition}_s{seed}"
        stage.mkdir(parents=True)
        rows = [{"method": condition, "seed": seed, "joint": j, "rmse": rmse, "correlation": c}
                for j, c in zip(["a", "b", "c"], correlation)]
        pd.DataFrame(rows).to_csv(stage / "results.csv", index=False)
        pd.DataFrame(rows).to_csv(stage / "uncertainty.csv", index=False)
        (stage / "copy_check.json").write_text(json.dumps({"copy_rate": copy_rate}))

    def test_rule(self):
        import tempfile
        from _experimental._2026_12_08_vlm_proprioception.go_no_go import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in range(3):
                base = root / "visual_proprioception_transfer" / f"selfvp_vit_s{seed}"
                base.mkdir(parents=True)
                pd.DataFrame([{"method": "vit", "regressor": r, "seed": seed, "joint": "a", "rmse": v}
                              for r, v in [("mean", 0.25), ("mlp", 0.2)]]).to_csv(base / "results.csv", index=False)
                self.write(root, "good", seed, 0.24, [0.5, 0.4, 0.31], 0.1)
                self.write(root, "copier", seed, 0.24, [0.5, 0.4, 0.31], 0.6)
                self.write(root, "blind", seed, 0.24, [0.5, 0.4, 0.1], 0.1)
                self.write(root, "one_bad_seed", seed, 0.26 if seed == 2 else 0.2, [0.5, 0.4, 0.31], 0.1)
            self.write(root, "one_seed", 0, 0.1, [0.9, 0.9, 0.9], 0.0)
            table = evaluate(root).set_index("condition")
            self.assertEqual(list(table.index[table["passes"]]), ["good"])
            self.assertFalse(table.loc["one_seed", "(1) beats mean"])
            self.assertFalse(table.loc["one_bad_seed", "(1) beats mean"])
            self.assertFalse(table.loc["copier", "(3)"])
            self.assertFalse(table.loc["blind", "(2)"])


if __name__ == "__main__":
    unittest.main()
