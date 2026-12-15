"""RoboPEPP precomputed boxes, as in repos/robopepp/bbox_grounding_dino/create_bbox.py.

Copied logic of create_bbox.py (commit c4a43d96) for a non-synthetic folder: the
lines 98-108 predict call with prompt "robotic arm .", thresholds 0.25/0.25,
lines 143-145 box conversion, and lines 173-185 keep the highest-confidence box
under key 'bonuding_boxes'. Differences, recorded in PROGRESS as deviations:
IMAGE_FOLDER/SAVE_FOLDER come from argv instead of being hardcoded (lines 51-52),
and SAM2 (lines 76-79) is not built because its masks are never used for the box.
Run from repos/robopepp/bbox_grounding_dino/Grounded-SAM-2 as cwd.
"""
import json
import os
import sys

import numpy as np
import torch
import tqdm
from torchvision.ops import box_convert
from grounding_dino.groundingdino.util.inference import load_model, load_image, predict

TEXT_PROMPT = "robotic arm ."
GROUNDING_DINO_CONFIG = "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = "gdino_checkpoints/groundingdino_swint_ogc.pth"
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25

image_folder, save_folder = sys.argv[1], sys.argv[2]
os.makedirs(save_folder, exist_ok=True)
files = sorted(f for f in os.listdir(image_folder) if f.endswith(".jpg"))
model = load_model(model_config_path=GROUNDING_DINO_CONFIG,
                   model_checkpoint_path=GROUNDING_DINO_CHECKPOINT, device="cuda")
n_empty = 0
for file in tqdm.tqdm(files, mininterval=30):
    save_name = os.path.join(save_folder, file).replace(".jpg", ".json")
    if os.path.exists(save_name):
        continue
    image_source, image = load_image(os.path.join(image_folder, file))
    boxes, confidences, labels = predict(model=model, image=image, caption=TEXT_PROMPT,
                                         box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD)
    if confidences.shape[0] == 0:
        # create_bbox.py would raise on argmax of an empty list; record and skip.
        n_empty += 1
        print("NO_BOX", file, flush=True)
        continue
    h, w, _ = image_source.shape
    boxes = boxes * torch.Tensor([w, h, w, h])
    input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
    max_ind = int(np.argmax(confidences.numpy().tolist()))
    with open(save_name, "w") as f:
        json.dump({"bonuding_boxes": input_boxes[max_ind].tolist()}, f)
print("BBOX_DONE n_files", len(files), "n_empty", n_empty)
