"""ACT component for robot-controller graphs: from the current image and the
measured joints to one action. See act.py for the network."""

from collections import deque
from pathlib import Path

import torch

from exp_run_config import Config
from robot_controller.abstract_rcco import AbstractRCComponent
from robot_controller.act import ACT
from sensorprocessing.sp_helper import SensorPreprocessor


Config.PROJECTNAME = "BerryPicker"


class RCCO_ACT(AbstractRCComponent):
    """The network predicts a chunk of actions; action_selection chooses one:

    * chunk: carry out the whole chunk, then predict the next one;
    * temporal_ensemble: predict a chunk at every step, and average all the
      predictions made for this step. The oldest has the largest weight.
    """

    ACTION_SELECTIONS = {"chunk", "temporal_ensemble"}
    ENSEMBLE_DECAY = 0.01

    def __init__(self, exp_rcco, *, load_state=True):
        super().__init__(exp_rcco)
        self.action_selection = exp_rcco["action_selection"]
        if self.action_selection not in self.ACTION_SELECTIONS:
            raise ValueError(
                f"action_selection must be one of "
                f"{sorted(self.ACTION_SELECTIONS)}, got {self.action_selection!r}")
        self.output_size = exp_rcco["output_size"]
        self.chunk_size = exp_rcco["chunk_size"]
        self.inputs.update({"image": None, "joints": None})
        self.outputs["a"] = None
        self.input_sizes.update({"image": None, "joints": exp_rcco["joints_size"]})
        self.output_sizes["a"] = self.output_size
        # the chunks which contain an action for the current step, oldest first
        self.chunks = deque(maxlen=self.chunk_size)
        self.age = 0  # steps carried out of the newest chunk (chunk)
        self.preprocessor = SensorPreprocessor(exp_rcco)
        self.model = ACT(exp_rcco).to(Config().runtime["device"])
        if load_state:
            self.load()

    def _model_path(self):
        return Path(self.exp["data_dir"], self.exp["model_file"])

    def load_state(self, path=None):
        path = path or self._model_path()
        self.model.load_state_dict(torch.load(
            path, map_location=Config().runtime["device"], weights_only=True))
        self.model.eval()
        return path

    def load(self):
        return self.load_state()

    def save_state(self, path=None):
        path = path or self._model_path()
        torch.save(self.model.state_dict(), path)
        return path

    def save(self):
        return self.save_state()

    def trainable_parameters(self):
        return self.model.parameters()

    def architecture_signature(self):
        return {"type": "ACT", **{name: self.exp[name] for name in (
            "image_size", "joints_size", "output_size", "chunk_size",
            "hidden_size", "heads", "feedforward_size", "encoder_layers",
            "decoder_layers", "z_size")}}

    def preprocess_capture(self, capture):
        return self.preprocessor.from_capture(capture)

    def _predict_chunk(self):
        device = Config().runtime["device"]
        self.model.eval()
        with torch.inference_mode():
            chunk, _, _ = self.model(
                self.inputs["image"].to(device),
                self.inputs["joints"].to(device).view(1, -1))
        if not torch.isfinite(chunk).all():
            raise FloatingPointError("ACT produced non-finite output")
        return chunk[0]

    def propagate(self):
        if self.action_selection == "chunk":
            if not self.chunks or self.age == self.chunk_size:
                self.chunks.clear()
                self.chunks.append(self._predict_chunk())
                self.age = 0
            action = self.chunks[0][self.age]
            self.age += 1
        else:
            self.chunks.append(self._predict_chunk())
            count = len(self.chunks)
            # the oldest chunk was predicted count - 1 steps ago
            predictions = torch.stack([
                chunk[count - 1 - i] for i, chunk in enumerate(self.chunks)])
            weights = torch.exp(-self.ENSEMBLE_DECAY * torch.arange(
                count, device=predictions.device))
            action = weights @ predictions / weights.sum()
        self.outputs["a"] = action[None]
        self.dirty = False
        return True

    def reset_context(self):
        self.chunks.clear()
        self.age = 0
        super().reset_context()
