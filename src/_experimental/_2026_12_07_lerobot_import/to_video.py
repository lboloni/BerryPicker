"""Storing an imported pack as video, with BerryPicker's own code.

``to_demopack.convert`` writes one jpg per frame and camera. This module turns
each demonstration of the pack into one ``video_<camera>.mp4`` per camera with
``demonstration.Demonstration.move_to_video`` (the conversion every
BerryPicker demonstration goes through), and deletes the jpgs.

This is the one place of the importer that imports BerryPicker; it expects
BerryPicker's ``src`` directory two levels up.
"""

import pathlib
import sys

import yaml

SRC = pathlib.Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from demonstration.demonstration import Demonstration  # noqa: E402


class PackExp:
    """The two things ``Demonstration`` needs from a demonstration exp/run:
    the directory of the demonstrations and the camera parameters."""

    def __init__(self, pack_dir):
        self.pack_dir = pathlib.Path(pack_dir)
        description = yaml.safe_load(open(self.pack_dir / f"{self.pack_dir.name}.yaml"))
        self.values = {"cameras": description["cameras"]}

    def data_dir(self):
        return self.pack_dir

    def __getitem__(self, key):
        return self.values[key]


def pack_to_video(pack_dir, delete_img_files=True):
    """Convert every demonstration of the pack to video; returns the number of
    frames per demonstration."""
    exp = PackExp(pack_dir)
    frames = {}
    for demo_dir in sorted(d for d in exp.pack_dir.iterdir() if d.is_dir()):
        demo = Demonstration(exp, demo_dir.name)
        demo.move_to_video(delete_img_files=delete_img_files)
        frames[demo_dir.name] = demo.metadata["maxsteps"]
    return frames
