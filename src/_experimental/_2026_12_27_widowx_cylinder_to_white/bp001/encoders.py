"""One function which creates any of the encoders of the report, with process(images) -> latents."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.ops.misc import FrozenBatchNorm2d

from exp_run_config import Config
from sensorprocessing.sp_random_projection_cnn import _RandomProjectionCNN
from sensorprocessing.vit_helper import create_image_preprocessing, resize_if_needed
from visual_proprioception.transfer.transfer_sp import create_transfer_sp

LATENT_SIZE = 256


class PixelsRandomProjection:
    """Reference: random projection of the image itself."""

    def __init__(self, seed):
        generator = torch.Generator().manual_seed(seed)
        signs = torch.empty(LATENT_SIZE, 3 * 256 * 256).bernoulli_(0.5, generator=generator) * 2 - 1
        self.projection = (signs / math.sqrt(LATENT_SIZE)).to(Config().runtime["device"])

    def encode(self, images):
        return F.linear(images.flatten(1), self.projection)


class ResNet18RandomProjection(_RandomProjectionCNN):
    """Random projection of the ResNet-18 of ACT (act.py): without its pooling and classifier, with frozen
    batch norm."""

    weights_enum = models.ResNet18_Weights

    def create_feature_extractor(self, weights):
        resnet = models.resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
        return nn.Sequential(*list(resnet.children())[:-2])


def act_backbone(run):
    """The ResNet-18 of the ACT trained by the run of robot_controller_training."""
    exp = Config().get_experiment("robot_controller_training", run)
    state = torch.load(exp.data_dir() / "components" / "act.pth", map_location="cpu")
    return {name[len("backbone."):]: value for name, value in state.items() if name.startswith("backbone.")}


def create_sp_of(exp):
    return create_transfer_sp(Config().get_experiment(exp["sp_experiment"], exp["sp_run"]))


def create_encoder(exp):
    """exp: a run of bp001_encoder. The result maps [n, 3, 256, 256] in [0, 1] to [n, size]."""
    if exp["kind"] == "pixels_randproj":
        return PixelsRandomProjection(exp["random_seed"]).encode
    if exp["kind"] == "resnet18":
        enc = ResNet18RandomProjection(exp["projection"])
        if exp["act_run"] is not None:
            enc.feature_extractor.load_state_dict(act_backbone(exp["act_run"]))
        return enc.encode
    if exp["kind"] == "sp":
        sp = create_sp_of(exp)
        # the ViTs take 224 pixels; the ViT of sp_vit.py resizes in the same way itself
        _, resize = create_image_preprocessing(sp.exp["image_size"])
        return lambda images: sp.enc.encode(resize_if_needed(images, resize))
    raise ValueError(f"No encoder of the kind {exp['kind']}")


def create_own_decoder(exp):
    """The decoder of an encoder with has_decoder: latents [n, size] to images [n, 3, 256, 256] in [0, 1]."""
    return create_sp_of(exp).enc.decode


@torch.no_grad()
def encode_images(encode, images, batch_size=64):
    """images: [n, 3, 256, 256], uint8. The latents, on the CPU."""
    device = Config().runtime["device"]
    return torch.cat([encode(batch.to(device).float() / 255).float().cpu()
                      for batch in images.split(batch_size)])


def load_images(table):
    """The images of rows of a pair set (columns video and step): [n, 3, 256, 256], uint8, RGB. Each video
    is read once, from the start."""
    import cv2
    import numpy as np

    images = [None] * len(table)
    for video, rows in table.reset_index(drop=True).groupby("video", sort=False):
        wanted = dict(zip(rows.index, rows.step))
        capture, frames, step = cv2.VideoCapture(video), {}, 0
        while len(frames) < len(set(wanted.values())):
            ok, frame = capture.read()
            assert ok, f"{video} has no frame {step}"
            if step in wanted.values():
                frames[step] = frame
            step += 1
        capture.release()
        for k, s in wanted.items():
            image = cv2.cvtColor(frames[s], cv2.COLOR_BGR2RGB)
            assert image.shape == (256, 256, 3)
            images[k] = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
    return torch.stack(images)
