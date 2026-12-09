"""PLAN-SegmentedDatasets step S3 (PLAN-Norris-2026-12-09, W8): the STL-10 image set of
DESIGN-Datasets.md, for the VAE control C4: the 5,000 training images of STL-10 (96 x 96),
resized to 128 x 128 (bicubic), saved as PNG files in the order of the dataset: the first 4,500
into <demopacks>/_nonrobot/stl10/training/, the last 500 into validation/.

usage: python build_stl10.py"""
import pathlib
import sys

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "consistency"))
from common import DEMOPACKS, WORK  # noqa: E402

OUT = DEMOPACKS / "_nonrobot" / "stl10"
TRAINING, SIZE = 4500, 128


def write_images(images, out, training=TRAINING, size=SIZE):
    """images: PIL images, in order; the first training go to out/training, the rest to
    out/validation. Returns the number of images in each."""
    counts = {"training": 0, "validation": 0}
    for index, image in enumerate(images):
        split = "training" if index < training else "validation"
        directory = pathlib.Path(out, split)
        directory.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").resize((size, size), Image.BICUBIC).save(directory / f"{index:05d}.png")
        counts[split] += 1
    return counts


if __name__ == "__main__":
    from torchvision.datasets import STL10
    dataset = STL10(root=str(WORK / "stl10"), split="train", download=True)
    print(write_images((image for image, _ in dataset), OUT), "->", OUT)
