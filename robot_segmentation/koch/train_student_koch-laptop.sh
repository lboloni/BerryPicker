#!/bin/bash
# The paths of Norris; override them for another machine.
FLOWS=${FLOWS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer}
DEMOPACKS=${DEMOPACKS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer}
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
MODELS=$FLOWS/segmentation_models
set -e
cd $BERRYPICKER
# The real-time segmenter of koch-laptop: a YOLO26 student trained on SAM 3.1 labels of the
# sp_training frames of camera laptop (PLAN-Norris B4), as run in the night of 2026-12-08.
# 1. the split (sp_training episodes; 20 % of them for validation, the vp_testing ones for the test)
python robot_segmentation/prepare_student_split.py $MODELS koch-laptop
# 2. the SAM 3.1 labels, every 2nd frame
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli label --pack-path $DEMOPACKS/koch-pickplace-lego --result-dir $MODELS/koch-laptop --teacher sam3 \
  --sam3-ckpt $MODELS/sam3.1_multiplex.pt --sam3-prompt "robot arm" --camera laptop \
  --split $MODELS/koch-laptop/split.json --no-sam3-stabilize --step 2
# 3. the student
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train --pack-path $DEMOPACKS/koch-pickplace-lego --result-dir $MODELS/koch-laptop --teacher sam3 \
  --arch yolo26_semantic --weights $MODELS/yolo26n-seg.pt --camera laptop --split $MODELS/koch-laptop/split.json
