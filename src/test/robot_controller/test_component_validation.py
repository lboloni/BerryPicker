"""The problems of component_validation.py in a short version."""

import pathlib
import sys
import unittest

import torch


SOURCE_ROOT = pathlib.Path(__file__).parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from exp_run_config import Config
from robot_controller.component_validation import (
    choose_actions, log_likelihoods, mixture, predicted_mixture,
    sample_one_value, train_linear, train_mdn, validate_memory, weight_above)


class TestComponentValidation(unittest.TestCase):
    def setUp(self):
        device = Config().runtime["device"]
        self.addCleanup(Config().runtime.__setitem__, "device", device)
        Config().runtime["device"] = "cpu"
        torch.manual_seed(0)

    def test_lstm_remembers_the_first_input(self):
        exp = {"architecture": "plain", "input_size": 8, "hidden_size": 16,
               "num_layers": 2}
        _, correct = validate_memory(exp, noise_steps=10, updates=500)
        self.assertGreaterEqual(correct, 0.95)
        _, correct = validate_memory(
            exp, noise_steps=10, updates=500, only_last_input=True)
        self.assertLess(correct, 0.6)

    def test_mdn_learns_two_answers(self):
        distribution = mixture([0.2, 0.8], [0.02, 0.02], [0.3, 0.7])
        targets = sample_one_value(distribution)
        mdn, _ = train_mdn(targets, updates=1500)
        predicted = predicted_mixture(mdn)
        self.assertAlmostEqual(weight_above(predicted, 0.5), 0.7, delta=0.05)
        true, learned = log_likelihoods(distribution, predicted)
        self.assertAlmostEqual(learned, true, delta=0.1)
        sampled = choose_actions(mdn, "sample")
        self.assertAlmostEqual(
            (sampled > 0.5).float().mean().item(), 0.7, delta=0.05)
        chosen = choose_actions(mdn, "maximum_likelihood")
        self.assertTrue(((chosen - 0.8).abs() < 0.03).all())
        # one number can only be the average of the two answers
        self.assertAlmostEqual(
            train_linear(targets, updates=500), 0.62, delta=0.1)


if __name__ == "__main__":
    unittest.main()
