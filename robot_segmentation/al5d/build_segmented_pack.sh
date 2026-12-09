#!/bin/bash
# The paths of Norris; override them for another machine.
FLOWS=${FLOWS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer}
DEMOPACKS=${DEMOPACKS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer}
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
MODELS=$FLOWS/segmentation_models
set -e
cd $BERRYPICKER
# The segmented pack(s) of al5d-real, al5d-oct-sim (PLAN-Norris B5): video_<camera>_offline.mp4 and,
# for the targets, video_<camera>_realtime.mp4, with the segmenters of segmentation_choice.yaml.
cd src/_experimental/_2026_12_07_proprio_transfer
python build_segmented_packs.py al5d-real al5d-oct-sim
