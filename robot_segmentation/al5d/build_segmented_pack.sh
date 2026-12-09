#!/bin/bash
# The paths of this machine, from its BerryPicker settings (robot_segmentation/paths.sh).
source "$(dirname "$0")/../paths.sh"
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
set -e
cd $BERRYPICKER
# The segmented pack(s) of al5d-real, al5d-oct-sim (PLAN-Norris B5): video_<camera>_offline.mp4 and,
# for the targets, video_<camera>_realtime.mp4, with the segmenters of segmentation_choice.yaml.
cd src/_experimental/_2026_12_07_proprio_transfer
python build_segmented_packs.py al5d-real al5d-oct-sim
