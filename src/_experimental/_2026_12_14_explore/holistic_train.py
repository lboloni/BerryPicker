"""Run Holistic's scripts/train.py unchanged except for the HRNet ImageNet init
(skipped as in holistic_test.py; the file is not public). For the timing of
step E2.6 only: the weights of this run are not kept.
Run with cwd = repos/holistic: python holistic_train.py --config <config.yaml>
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
from lib.models.backbones import HRnet  # noqa: E402

_orig = HRnet.PoseHighResolutionNet.init_weights
HRnet.PoseHighResolutionNet.init_weights = lambda self, pretrained='': _orig(self, pretrained='')
sys.argv = ["scripts/train.py"] + sys.argv[1:]
runpy.run_path("scripts/train.py", run_name="__main__")
