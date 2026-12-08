"""Unit tests of the VLM proprioception (src/_experimental/_2026_12_08_vlm_proprioception):
the answer parsing, the units, the context, the fake backend and the uncertainty measures.
No model, no data and no network are needed."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from _experimental._2026_12_08_vlm_proprioception.vlm_backends import (
    CostNotConfirmed, MeanBackend, check_cost, estimate)
from _experimental._2026_12_08_vlm_proprioception.vlm_context import (
    ParseFailure, build_context, parse_answer, to_normalized, to_physical)
from _experimental._2026_12_08_vlm_proprioception.vlm_uncertainty import field_metrics, mean_predictor_nll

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
        self.exp = {"prompt": "al5d-real_L2.md"}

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


class FakeBackendTests(unittest.TestCase):
    def test_reproduces_the_mean_predictor(self):
        targets = torch.tensor([[0.25, 0.0], [0.75, 1.0], [0.5, 0.5]])
        context = build_context({"prompt": "al5d-real_L2.md"}, ROBOT,
                                torch.zeros(3, 3, 8, 8, dtype=torch.uint8), targets)
        values, sigmas, texts = estimate(MeanBackend({}), context, b"")
        np.testing.assert_allclose(to_normalized(ROBOT, values), targets.mean(0).numpy(), atol=1e-6)
        self.assertAlmostEqual(sigmas["heading"], float(np.std([-90.0, 90.0, 0.0])), places=4)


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


if __name__ == "__main__":
    unittest.main()
