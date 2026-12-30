"""Images from a fixed latent: a decoder trained afterwards, the same for all encoders."""

import numpy as np
import torch
import torch.nn as nn

from sensorprocessing.conv_vae_neo import ConvAutoencoderBase


class LatentDecoder(ConvAutoencoderBase):
    """The decoder of the Neo VAE, for a latent of any size."""

    def __init__(self, latent_size):
        super().__init__({"image_size": [256, 256], "latent_size": latent_size})
        del self.encoder

    def _build_latent(self, exp):
        pass

    def forward(self, z):
        return self.decode(z)


def train_decoder(z, images, z_validation, images_validation, exp):
    """z: [n, size], scaled; images: [n, 3, 256, 256], uint8, on the GPU. The same training as that
    of the Neo VAE; the epoch with the lowest error on the validation part is kept."""
    torch.manual_seed(exp["random_seed"])
    batch_size = exp["decoder_batch_size"]
    model = LatentDecoder(z.shape[1]).to(z.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=exp["decoder_learning_rate"],
                                 weight_decay=exp["decoder_weight_decay"])
    best_loss, best_model, waited = float("inf"), None, 0
    for epoch in range(exp["decoder_epochs"]):
        model.train()
        for batch in torch.randperm(len(z), device=z.device).split(batch_size):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(z[batch]), images[batch].float() / 255).backward()
            nn.utils.clip_grad_norm_(model.parameters(), exp["decoder_grad_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses = [nn.functional.mse_loss(model(part), target.float() / 255).item() for part, target in zip(
                z_validation.split(batch_size), images_validation.split(batch_size))]
        loss, waited = np.mean(losses), waited + 1
        if loss < best_loss:
            best_loss, waited = loss, 0
            best_model = {name: value.clone() for name, value in model.state_dict().items()}
        if waited >= exp["decoder_early_stopping_patience"]:
            break
    print(f"Decoder: {epoch + 1} epochs, lowest validation error {best_loss:.5f}")
    model.load_state_dict(best_model)
    return model


def psnr(decoded, target):
    """[n] in dB, over the whole images."""
    error = (decoded - target).square().mean((1, 2, 3))
    return (-10 * torch.log10(error.clamp_min(1e-10))).cpu().numpy()


def decode_metrics(errors):
    """The median PSNR over the testing part. errors: with the column psnr, and psnr_own for the decoder of
    the encoder itself."""
    import pandas as pd
    return pd.DataFrame([{"metric": c, "value": errors[c].median()} for c in errors.columns if c.startswith("psnr")])
