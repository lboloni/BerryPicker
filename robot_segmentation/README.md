# Robot segmentation

The segmentation of each robot in the ProprioTransfer night run on Norris (PLAN-Norris, 2026-12-08): one directory per robot with the code that was run for it, its settings and its contact sheet.

**[night_contact_sheets.pdf](night_contact_sheets.pdf)**: all robots, one page each, the same frames original, offline-segmented and real-time-segmented, with the labels.

**Design documents:**
- [DESIGN-ConsistentSegmentation.md](DESIGN-ConsistentSegmentation.md): the review of each robot's segmentation against the rule that a part (such as the base) is in every frame or in none, with the measured flicker and the techniques to enforce it.
- [DESIGN-ExtendedSegmentedImage.md](DESIGN-ExtendedSegmentedImage.md): the segmented frame on a canvas 50 % larger on every side, with the cut-off parts of the robot filled in from the kinematics, the other frames and the other cameras.

**Plans and results** (implemented 2026-12-08; code in `consistency/` and `extension/`):
- [PLAN-ConsistentSegmentation.md](PLAN-ConsistentSegmentation.md) → [RESULTS-ConsistentSegmentation.md](RESULTS-ConsistentSegmentation.md): the fixed masks, the retrained real-time students and the `-segfix` packs, with before/after images per robot.
- [PLAN-ExtendedSegmentedImage.md](PLAN-ExtendedSegmentedImage.md) → [RESULTS-ExtendedSegmentedImage.md](RESULTS-ExtendedSegmentedImage.md): the 512 × 512 extended images from the fitted MuJoCo models, with before/after images per robot. The joint-mapping fixes of the Koch and the ALOHA, and how to reverse them: [extension/MAPPING-Fixes.md](extension/MAPPING-Fixes.md).

| Robot | Setups | Offline | Real time |
|---|---|---|---|
| [Lynxmotion AL5D](al5d/README.md) | al5d-real | YOLO26 student of the AL5D | YOLO26 student of the AL5D |
| [Lynxmotion AL5D](al5d/README.md) | al5d-oct-sim | YOLO26 student of the AL5D | none (a source only) |
| [SO-101 (LeRobot svla_so101_pickplace)](so101/README.md) | so101-side | SAM 3.1 (prompt "robot arm") | own YOLO26 student (on SAM 3.1 labels) |
| [Koch v1.1 (LeRobot koch_pick_place_5_lego)](koch/README.md) | koch-laptop | SAM 3.1 (prompt "robot arm") | own YOLO26 student (on SAM 3.1 labels) |
| [ViperX 300 of the static ALOHA (left arm)](aloha/README.md) | aloha-high | SAM 3.1 (prompt "robot arm") | none (a source only) |
| [Franka Panda (DREAM)](panda/README.md) | panda | SAM 3.1 (prompt "robot arm") | own YOLO26 student (on SAM 3.1 labels) |
| [Unitree G1, left arm](g1/README.md) | g1 | SAM 3.1 (prompt "robot arm") | none (a source only) |
| [UR5 (berkeley_autolab_ur5)](ur5/README.md) | ur5 | SAM 3.1 (prompt "robot arm") | own YOLO26 student (on SAM 3.1 labels) |

**Why these segmenters** (the segmentation study, B4; `results/night_2026-12-08/B4_segmentation_assessment.md` of the paper repository): SAM 3.1 is the best segmenter but takes 240-1000 ms/frame, so it is only used offline. The AL5D students work on the AL5D and the SO-101 only (IoU 0.64-0.85 with SAM 3.1, 0.02-0.36 on the others), so every other target got its own YOLO26 student, trained on SAM 3.1 labels (12-28 ms/frame). ALOHA, G1 and the October AL5D sim were only sources, so they have no real-time segmentation.

**Shared code** (not moved): the CLI of `src/_experimental/_2026_11_robot_segmentation` (inventory, baseline, label, train), and in `src/_experimental/_2026_12_07_proprio_transfer` `segmentation_choice.yaml`, `build_segmented_packs.py`, `segmentation_study.py` and `night_contact_sheet.py` (these sheets). `prepare_student_split.py` here writes the split of a real-time student.

**Models** are not in git: `<segmentation_models_path>` = `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models` on Norris (SAM 3.1 checkpoint, YOLO26 weights, the students).

**The derived datasets** (`datasets/`, PLAN-SegmentedDatasets.md of the paper repository; DESIGN-Datasets.md): `build_datasets.py <config> <technique>...` writes the packs `<pack>-segmented`, `-extended`, `-exthidden` and `-background` next to the original pack, from the fixed offline masks (`<work>/fixed/`) and, for `extended`, the fitted cameras of `extension/`; resumable, with `BUILD.json` per pack. `build_stl10.py` writes the STL-10 image set (`<demopacks>/ProprioTransfer/_nonrobot/stl10/`). `contact_sheets.py <out>` reads the frames back from the packs; `check_datasets.py <out>` writes `RESULTS-Datasets.md` and `checks.yaml`. Tests: `test_build_datasets.py`. The video writer of `Demonstration` returns white as about (250, 253, 251), as in the earlier `-segfix` packs.
