#!/bin/bash
# The paths of Norris; override them for another machine.
FLOWS=${FLOWS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer}
DEMOPACKS=${DEMOPACKS:-/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer}
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
MODELS=$FLOWS/segmentation_models
set -e
cd $BERRYPICKER
# The real-time segmenter of panda: a YOLO26 student trained on SAM 3.1 labels of the
# sp_training frames of camera dev000 (PLAN-Norris B4), as run in the night of 2026-12-08.
# 1. the split (sp_training episodes; 20 % of them for validation, the vp_testing ones for the test)
python robot_segmentation/prepare_student_split.py $MODELS panda
# 2. the SAM 3.1 labels, every 2nd frame
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli label --pack-path $DEMOPACKS/panda-dream-freeform-shuffled --result-dir $MODELS/panda --teacher sam3 \
  --sam3-ckpt $MODELS/sam3.1_multiplex.pt --sam3-prompt "robot arm" --camera dev000 \
  --split $MODELS/panda/split.json --no-sam3-stabilize --step 2
# 3. the student
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train --pack-path $DEMOPACKS/panda-dream-freeform-shuffled --result-dir $MODELS/panda --teacher sam3 \
  --arch yolo26_semantic --weights $MODELS/yolo26n-seg.pt --camera dev000 --split $MODELS/panda/split.json
