"""The network of ACT, Action Chunking with Transformers (Zhao, Kumar, Levine,
Finn, RSS 2023), after github.com/tonyzhaozh/act: from one image and the
measured joints to the next chunk_size actions."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import get_model
from torchvision.ops import FrozenBatchNorm2d


def sine_positions(count, size):
    """[count, size]: the sines and cosines which tell a transformer the
    position of each of count tokens."""
    frequencies = 10000 ** (-torch.arange(0, size, 2) / size)
    angles = torch.arange(count)[:, None] * frequencies
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def grid_positions(rows, columns, size):
    """[rows * columns, size]: half of the values tell the row, half the column."""
    return torch.cat([
        sine_positions(rows, size // 2).repeat_interleave(columns, dim=0),
        sine_positions(columns, size // 2).repeat(rows, 1)], dim=1)


class ACT(nn.Module):
    """forward(image, joints) gives the chunk for the robot, with z = 0.
    With the recorded chunk, z comes from it, as in the training."""

    def __init__(self, exp):
        super().__init__()
        size = exp["hidden_size"]
        self.z_size = exp["z_size"]
        layer = {"d_model": size, "nhead": exp["heads"],
                 "dim_feedforward": exp["feedforward_size"],
                 "dropout": exp["dropout"], "batch_first": True}

        # the image: ResNet-18 without its pooling and classifier; it shrinks
        # the image 32 times
        backbone = get_model("resnet18", weights=exp["backbone_weights"],
                             norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.image_projection = nn.Conv2d(512, size, 1)
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
        rows, columns = (-(-side // 32) for side in exp["image_size"])
        self.register_buffer("cells", grid_positions(rows, columns, size))

        # the policy: z, joints and image -> chunk
        self.z_projection = nn.Linear(self.z_size, size)
        self.joints_projection = nn.Linear(exp["joints_size"], size)
        self.token_positions = nn.Parameter(torch.randn(2, size))  # z and joints
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer), exp["encoder_layers"])
        self.queries = nn.Parameter(torch.randn(exp["chunk_size"], size))
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer), exp["decoder_layers"])
        self.output = nn.Linear(size, exp["output_size"])

        # only in the training: joints and recorded chunk -> z
        self.summary = nn.Parameter(torch.randn(1, size))
        self.z_joints_projection = nn.Linear(exp["joints_size"], size)
        self.z_actions_projection = nn.Linear(exp["output_size"], size)
        self.register_buffer(
            "z_positions", sine_positions(2 + exp["chunk_size"], size))
        self.z_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer), exp["encoder_layers"])
        self.z_distribution = nn.Linear(size, 2 * self.z_size)

    def encode_chunk(self, joints, actions, exists):
        """The mean and the log-variance of z for recorded chunks."""
        tokens = torch.cat([
            self.summary.expand(len(joints), 1, -1),
            self.z_joints_projection(joints)[:, None],
            self.z_actions_projection(actions)], dim=1)
        missing = F.pad(~exists, (2, 0), value=False)
        encoded = self.z_encoder(
            tokens + self.z_positions, src_key_padding_mask=missing)
        return self.z_distribution(encoded[:, 0]).chunk(2, dim=1)

    def forward(self, image, joints, actions=None, exists=None):
        """image [B, 3, H, W], joints [B, joints]; in the training also
        actions [B, chunk, output] and exists [B, chunk], which is false for
        the actions after the end of the demonstration. Returns the chunk
        [B, chunk, output], and the mean and log-variance of z (None if z = 0)."""
        if actions is None:
            mean = log_variance = None
            z = torch.zeros(len(joints), self.z_size, device=joints.device)
        else:
            mean, log_variance = self.encode_chunk(joints, actions, exists)
            z = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        features = self.image_projection(
            self.backbone((image - self.image_mean) / self.image_std))
        tokens = torch.stack(
            [self.z_projection(z), self.joints_projection(joints)], dim=1)
        encoded = self.encoder(torch.cat([
            tokens + self.token_positions,
            features.flatten(2).transpose(1, 2) + self.cells], dim=1))
        queries = self.queries.expand(len(joints), -1, -1)
        return self.output(self.decoder(queries, encoded)), mean, log_variance


def act_loss(output, actions, exists, kl_weight):
    """The L1 error of the actions that exist + kl_weight * the KL term of z."""
    chunk, mean, log_variance = output
    l1 = (chunk - actions).abs()[exists].mean()
    kl = -0.5 * (1 + log_variance - mean ** 2 - log_variance.exp()).sum(dim=1).mean()
    return l1 + kl_weight * kl
