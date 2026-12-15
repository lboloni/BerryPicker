"""Run Holistic's scripts/test.py unchanged except for the HRNet ImageNet init.

get_hrnet (repos/holistic/lib/models/backbones/HRnet.py:613-621) always calls
init_weights(pretrained='./models/hrnet_w32-36af842e_roc.pth') and raises
ValueError when the file is missing (HRnet.py:601-603). The file is not
publicly downloadable. At test time every weight is then replaced by the
checkpoint (scripts/test.py:66, load_state_dict, strict), so the ImageNet
init does not change the result. This wrapper makes init_weights skip the
file and then runs scripts/test.py as __main__ with the same argv.
Run with cwd = repos/holistic.
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
from lib.models.backbones import HRnet  # noqa: E402

_orig = HRnet.PoseHighResolutionNet.init_weights


def _init_weights_without_imagenet(self, pretrained=''):
    print("holistic_test.py: HRNet ImageNet init skipped (was", repr(pretrained), ")")
    return _orig(self, pretrained='')


HRnet.PoseHighResolutionNet.init_weights = _init_weights_without_imagenet
sys.argv = ["scripts/test.py"] + sys.argv[1:]
runpy.run_path("scripts/test.py", run_name="__main__")
