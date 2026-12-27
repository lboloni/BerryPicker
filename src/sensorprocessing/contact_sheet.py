"""Contact sheets: how well a VAE reproduces the images of a demonstration.
Used by ContactSheet_VAE.ipynb and Compare_Encoders.ipynb."""

import pathlib
import xml.etree.ElementTree as ElementTree

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from demonstration.demonstration import Demonstration
from exp_run_config import Config
from sensorprocessing.conv_vae_neo import ConvVAENeo
from sensorprocessing.sp_helper import get_transform_to_sp
from training_harness.checkpoints import model_file


Config.PROJECTNAME = "BerryPicker"

COLUMNS = 8         # images of a demonstration on a sheet
ERROR_SCALE = 0.25  # the darkest color of the error, the same in all the sheets
ENLARGED = 32       # side of the enlarged area around the cylinder, in pixels
# the camera of the Gazebo demonstrations, gazebo_camera_0
CAMERA_MODEL = pathlib.Path(
    __file__).parents[1] / "robot/widowx/simulation/fixed_camera.sdf"


def load_vae(exp):
    """The trained VAE of an exp/run of a Conv-VAE-Neo or a VAE-GAN."""
    device = Config().runtime["device"]
    vae = ConvVAENeo(exp).to(device)
    vae.load_state_dict(
        torch.load(model_file(exp), map_location=device, weights_only=True))
    return vae.eval()


def load_images(demo, camera, exp):
    """All the images of a demonstration, as the encoder sees them."""
    transform = get_transform_to_sp(exp)
    return torch.cat([demo.get_image(i, camera, transform)[0].cpu()
                      for i in range(demo.metadata["maxsteps"])])


def load_demonstration(entry):
    run, name, _ = entry
    return Demonstration(Config().get_experiment("demonstration", run), name)


def in_batches(function, images, batch_size=64):
    """The results of the function on the images, calculated in batches."""
    device = Config().runtime["device"]
    with torch.no_grad():
        return torch.cat([function(batch.to(device)).cpu()
                          for batch in images.split(batch_size)])


def reconstruct(vae, images):
    """The reconstructions from the mean of the latent, which is what the
    controller gets."""
    return in_batches(lambda batch: vae.decode(vae.encode(batch)), images)


def image_errors(images, reconstructions):
    """The mean squared error of every image."""
    return (images - reconstructions).pow(2).mean(dim=(1, 2, 3))


def psnr(error):
    return -10 * torch.log10(error)


def sheet_steps(images):
    """The steps on the sheet, spread evenly over the demonstration."""
    return np.linspace(0, len(images) - 1, COLUMNS).round().astype(int)


def cylinder_pixels(demo, image_size):
    """[steps, (row, column)] of the true position of the cylinder in the
    square images of gazebo_camera_0. The camera looks along its x axis."""
    model = ElementTree.parse(CAMERA_MODEL).getroot().find("model")
    pose = np.array(model.find("pose").text.split(), dtype=float)
    focal = 0.5 / np.tan(float(model.find(".//horizontal_fov").text) / 2)
    poses = [annotation["cylinder"]["pose"] for annotation in demo.annotations]
    positions = np.array([[pose["x"], pose["y"], pose["z"]] for pose in poses])
    forward, left, up = Rotation.from_euler(
        "xyz", pose[3:]).inv().apply(positions - pose[:3]).T
    return image_size * (
        0.5 - focal * np.stack([up, left], axis=1) / forward[:, None])


def enlarge(image, pixel):
    """The area of the image around the pixel, shifted to stay inside it."""
    row, column = np.clip(
        np.round(pixel).astype(int) - ENLARGED // 2, 0,
        image.shape[-1] - ENLARGED)
    return image[:, row:row + ENLARGED, column:column + ENLARGED]


def plot_sheet(rows, title, captions):
    """One page. rows: (label, images); an image [3, H, W] is shown as it is,
    an error [H, W] in blue. captions: row label -> texts below its images."""
    fig, axes = plt.subplots(
        len(rows), COLUMNS, figsize=(2 * COLUMNS, 2.25 * len(rows)),
        squeeze=False, layout="constrained")
    for row_axes, (label, images) in zip(axes, rows):
        for ax, image in zip(row_axes, images):
            if image.ndim == 3:
                ax.imshow(image.permute(1, 2, 0), interpolation="nearest")
            else:
                shown = ax.imshow(image, cmap="Blues", vmin=0, vmax=ERROR_SCALE)
            ax.set(xticks=[], yticks=[])
        if images[0].ndim == 2:
            fig.colorbar(shown, ax=row_axes, shrink=0.9)
        row_axes[0].set_ylabel(label)
        for ax, text in zip(row_axes, captions.get(label, [])):
            ax.set_xlabel(text)
    fig.suptitle(title)
    return fig
