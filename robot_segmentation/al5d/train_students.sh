#!/bin/bash
# The paths of Norris; override them for another machine.
FLOWS=${FLOWS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer}
DEMOPACKS=${DEMOPACKS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer}
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
MODELS=$FLOWS/segmentation_models
set -e
cd $BERRYPICKER
# The AL5D segmentation students (PLAN-Norris B4a): a U-Net and a YOLO26, both trained on
# SAM 3.1 labels of camera dev2 of the March 2025 pack, as run in the night of 2026-12-08.
# The YOLO26 one is the offline and the real-time segmenter of al5d-real and of al5d-oct-sim.
PACK=$DEMOPACKS/random-both-cameras-video
OUT=$MODELS/al5d_dev2
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli inventory --pack-path $PACK --result-dir $OUT --cameras dev2 --extract-eval
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli baseline --pack-path $PACK --result-dir $OUT --camera dev2 --split $OUT/split.json
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli label --pack-path $PACK --result-dir $OUT --teacher sam3 --sam3-ckpt $MODELS/sam3.1_multiplex.pt \
  --camera dev2 --split $OUT/split.json
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train --pack-path $PACK --result-dir $OUT --teacher sam3 --arch unet --camera dev2 --split $OUT/split.json
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train --pack-path $PACK --result-dir $OUT --teacher sam3 --arch yolo26_semantic \
  --weights $MODELS/yolo26n-seg.pt --camera dev2 --split $OUT/split.json
