"""Tests for ACT, the network and the component, at small sizes."""

import pathlib
import sys
import tempfile
import unittest

import torch


SOURCE_ROOT = pathlib.Path(__file__).parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from exp_run_config import Config
from robot_controller.act import ACT, act_loss
from robot_controller.graph_robot_controller import GraphRobotController
from robot_controller.rcco_act import RCCO_ACT


EXP = {"rcco-type": "ACT", "image_size": [64, 64], "backbone_weights": None,
       "joints_size": 2, "output_size": 2, "chunk_size": 4, "hidden_size": 32,
       "heads": 4, "feedforward_size": 64, "encoder_layers": 1,
       "decoder_layers": 1, "z_size": 4, "dropout": 0.0,
       "action_selection": "temporal_ensemble", "model_file": "act.pth"}


def train(model, batch, kl_weight, learning_rate, updates):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for _ in range(updates):
        optimizer.zero_grad()
        act_loss(model(*batch), *batch[2:], kl_weight).backward()
        optimizer.step()
    return model.eval()


class ACTTest(unittest.TestCase):
    def setUp(self):
        device = Config().runtime["device"]
        self.addCleanup(Config().runtime.__setitem__, "device", device)
        Config().runtime["device"] = "cpu"
        torch.manual_seed(0)


class TestNetwork(ACTTest):
    def test_learns_8_samples_by_heart(self):
        batch = (torch.rand(8, 3, 64, 64), torch.rand(8, 2),
                 torch.rand(8, 4, 2), torch.ones(8, 4, dtype=torch.bool))
        model = train(ACT(EXP), batch, kl_weight=10,
                      learning_rate=0.0001, updates=200)
        with torch.no_grad():
            chunk, _, _ = model(*batch[:2])  # with z = 0, as the robot runs
        self.assertLess((chunk - batch[2]).abs().mean(), 0.03)

    def test_missing_actions_do_not_change_the_loss(self):
        model = ACT(EXP).eval()
        image, joints = torch.rand(2, 3, 64, 64), torch.rand(2, 2)
        exists = torch.tensor([[True] * 4, [True, True, False, False]])
        actions = torch.rand(2, 4, 2)
        changed = actions.clone()
        changed[1, 2:] = 7.0
        losses = []
        for values in (actions, changed):
            torch.manual_seed(1)  # the same random part of z
            losses.append(act_loss(
                model(image, joints, values, exists), values, exists, 10).item())
        self.assertAlmostEqual(*losses, places=5)

    def test_z_tells_two_continuations_apart(self):
        # only with a small KL weight: with 10, the weight of the recipe, z is
        # not used, and both chunks come out the same (2026-12-27)
        actions = torch.stack([torch.full((4, 2), 0.2), torch.full((4, 2), 0.8)])
        batch = (torch.rand(1, 3, 64, 64).expand(2, -1, -1, -1),
                 torch.rand(1, 2).expand(2, -1), actions,
                 torch.ones(2, 4, dtype=torch.bool))
        model = train(ACT(EXP), batch, kl_weight=0.001,
                      learning_rate=0.001, updates=500)
        with torch.no_grad():
            chunks, _, _ = model(*batch)
        self.assertLess((chunks - actions).abs().max(), 0.1)


class TestComponent(ACTTest):
    def component(self, action_selection):
        """A component whose k-th prediction is the chunk 10 k + (0, 1, 2, 3)."""
        component = RCCO_ACT(
            {**EXP, "action_selection": action_selection}, load_state=False)
        self.predictions = 0

        def predict():
            self.predictions += 1
            values = 10.0 * self.predictions + torch.arange(4.0)
            return values[:, None].expand(-1, 2)

        component._predict_chunk = predict
        return component

    def run_steps(self, component, steps):
        actions = []
        for _ in range(steps):
            component.propagate()
            self.assertEqual(component.outputs["a"].shape, (1, 2))
            actions.append(component.outputs["a"][0, 0].item())
        return actions

    def test_chunk(self):
        component = self.component("chunk")
        self.assertEqual(self.run_steps(component, 6), [10, 11, 12, 13, 20, 21])
        self.assertEqual(self.predictions, 2)

    def test_temporal_ensemble(self):
        actions = self.run_steps(self.component("temporal_ensemble"), 5)
        weights = torch.exp(-0.01 * torch.arange(4.0))
        # the prediction made i steps ago for this step, oldest first
        expected = [
            10, (torch.tensor([11.0, 20]) @ weights[:2] / weights[:2].sum()).item(),
            (torch.tensor([12.0, 21, 30]) @ weights[:3] / weights[:3].sum()).item(),
            (torch.tensor([13.0, 22, 31, 40]) @ weights / weights.sum()).item(),
            (torch.tensor([23.0, 32, 41, 50]) @ weights / weights.sum()).item()]
        for action, value in zip(actions, expected):
            self.assertAlmostEqual(action, value, places=4)

    def test_reset_context_starts_again(self):
        for selection in RCCO_ACT.ACTION_SELECTIONS:
            component = self.component(selection)
            first = self.run_steps(component, 3)
            component.reset_context()
            self.predictions = 0
            self.assertEqual(self.run_steps(component, 3), first)

    def test_bundle_in_the_graph_gives_the_output_of_the_network(self):
        experiments = {
            "input": {"rcco-type": "Input"}, "joints": {"rcco-type": "Input", "size": 2},
            "act": EXP, "output": {"rcco-type": "Output", "size": 2}}
        controller_exp = {
            "components": {"image_input": {"run": "input"}, "joints_input": {"run": "joints"},
                           "act": {"run": "act"}, "robot_output": {"run": "output"}},
            "connections": [
                {"from_component": source, "from_output": port,
                 "to_component": target, "to_input": target_port}
                for source, port, target, target_port in (
                    ("image_input", "input", "act", "image"),
                    ("joints_input", "input", "act", "joints"),
                    ("act", "a", "robot_output", "output"))]}
        trained = RCCO_ACT(EXP, load_state=False)
        image, joints = torch.rand(1, 3, 64, 64), torch.rand(2)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory, "bundle.pth")
            torch.save({
                "schema_version": 1,
                "component_state_dicts": {"act": trained.model.state_dict()},
                "architectures": {"act": trained.architecture_signature()}}, path)
            controller = GraphRobotController(
                controller_exp, bundle_path=path,
                experiment_loader=lambda experiment, run: experiments[run])
        controller.reset_context()
        controller.receive_input("image_input", image)
        controller.receive_input("joints_input", joints)
        controller.propagate()
        with torch.no_grad():
            chunk, _, _ = trained.model.eval()(image, joints[None])
        torch.testing.assert_close(
            controller.read_output("robot_output"), chunk[:, 0])


if __name__ == "__main__":
    unittest.main()
