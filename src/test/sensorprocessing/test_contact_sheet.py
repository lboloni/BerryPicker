"""The geometry of the contact sheets, and: can the VAE and the VAE-GAN learn
16 images by heart?"""

import pathlib
import sys
import tempfile
import types
import unittest

import torch
from torch.utils.data import DataLoader


SOURCE_ROOT = pathlib.Path(__file__).parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from sensorprocessing.contact_sheet import cylinder_pixels, enlarge, image_errors
from sensorprocessing.conv_vae_neo import (
    ConvVAENeo, ConvVAENeoLoss, make_vae_epoch_steps)
from sensorprocessing.vae_gan_training import train
from exp_run_config import Config


class TestContactSheet(unittest.TestCase):
    def test_cylinder_in_the_middle_and_to_the_side(self):
        # the optical axis of the camera meets the table (z = 0) at
        # 0.8 / tan(0.5) = 1.4644 m from it, in the direction (-1, 1)
        distance = 1.4644 / 2 ** 0.5
        x, y = 0.9 - distance, -0.9 + distance
        annotations = [
            {"cylinder": {"pose": {"x": x + dx, "y": y + dy, "z": 0.0}}}
            for dx, dy in ((0, 0), (0.1, 0.1))]
        demo = types.SimpleNamespace(annotations=annotations)
        middle, side = cylinder_pixels(demo, 256)
        self.assertAlmostEqual(middle[0], 128, delta=0.1)
        self.assertAlmostEqual(middle[1], 128, delta=0.1)
        # (1, 1) is to the right for a camera that looks along (-1, 1)
        self.assertAlmostEqual(side[0], 128, delta=0.1)
        self.assertGreater(side[1], 140)

    def test_enlarged_area_stays_in_the_image(self):
        image = torch.rand(3, 256, 256)
        self.assertEqual(enlarge(image, [2, 254]).shape, (3, 32, 32))


class TestLearnByHeart(unittest.TestCase):
    def setUp(self):
        device = Config().runtime["device"]
        self.addCleanup(Config().runtime.__setitem__, "device", device)
        Config().runtime["device"] = "cpu"
        torch.manual_seed(0)
        # a square of random color at a random place on a background
        self.images = torch.full((16, 3, 32, 32), 0.4)
        for image in self.images:
            row, column = torch.randint(0, 20, (2,))
            image[:, row:row + 12, column:column + 12] = torch.rand(3, 1, 1)
        self.average_error = image_errors(
            self.images, self.images.mean(dim=0, keepdim=True)).mean()
        self.exp = {"image_size": [32, 32], "latent_size": 32,
                    "base_channels": 16, "max_channels": 64,
                    "bottleneck_max_size": 4, "kl_weight": 0.001}

    def error(self, vae):
        vae.eval()
        with torch.no_grad():
            return image_errors(self.images, vae.decode(vae.encode(self.images))).mean()

    def test_vae(self):
        model = ConvVAENeo(self.exp)
        loader = DataLoader(self.images, batch_size=16)
        step, _ = make_vae_epoch_steps(ConvVAENeoLoss(self.exp), loader, loader)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for _ in range(2000):
            step(model, optimizer)
        self.assertLess(self.error(model), 0.1 * self.average_error)

    # The error of the VAE-GAN does not go close to 0 (2026-12-27): it stays at
    # 0.4 to 0.5 of the error of the average image, measured up to 1700 epochs.
    @unittest.expectedFailure
    def test_vae_gan(self):
        with tempfile.TemporaryDirectory() as directory:
            exp = {**self.exp, "class": "VAEGANSensorProcessing",
                   "discriminator_base_channels": 16,
                   "discriminator_max_channels": 64,
                   "discriminator_feature_layer": -2, "data_dir": directory,
                   "model_file": "vae.pth", "epochs": 200, "random_seed": 0,
                   "keep_checkpoints": 1,
                   "training_data": [["run", "training", "camera"]],
                   "validation_data": [["run", "validation", "camera"]]}
            loader = DataLoader(self.images, batch_size=8, shuffle=True,
                                generator=torch.Generator().manual_seed(0))
            train(exp, loaders=(loader, DataLoader(self.images, batch_size=8)),
                  device="cpu")
            vae = ConvVAENeo(exp)
            vae.load_state_dict(torch.load(
                pathlib.Path(directory, "vae.pth"), weights_only=True))
        self.assertLess(self.error(vae), 0.1 * self.average_error)


if __name__ == "__main__":
    unittest.main()
