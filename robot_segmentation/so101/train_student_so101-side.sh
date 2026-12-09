#!/bin/bash
# The paths of this machine, from its BerryPicker settings (robot_segmentation/paths.sh).
source "$(dirname "$0")/../paths.sh"
BERRYPICKER=${BERRYPICKER:-$HOME/WORK/GitHub/BerryPicker}
set -e
cd $BERRYPICKER
# The real-time segmenter of so101-side: a YOLO26 student trained on SAM 3.1 labels of the
# sp_training frames of camera side (PLAN-Norris B4), as run in the night of 2026-12-08.
# 1. the split (sp_training episodes; 20 % of them for validation, the vp_testing ones for the test)
python robot_segmentation/prepare_student_split.py $MODELS so101-side
# 2. the SAM 3.1 labels, every 2nd frame
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli label --pack-path $DEMOPACKS/so101-svla-pickplace --result-dir $MODELS/so101-side --teacher sam3 \
  --sam3-ckpt $MODELS/sam3.1_multiplex.pt --sam3-prompt "robot arm" --camera side \
  --split $MODELS/so101-side/split.json --no-sam3-stabilize --step 2
# 3. the student
PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train --pack-path $DEMOPACKS/so101-svla-pickplace --result-dir $MODELS/so101-side --teacher sam3 \
  --arch yolo26_semantic --weights $MODELS/yolo26n-seg.pt --camera side --split $MODELS/so101-side/split.json
