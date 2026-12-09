# Robot segmentation: Koch v1.1 (LeRobot koch_pick_place_5_lego)

What the night run on Norris (PLAN-Norris, 2026-12-08) used to segment this robot, and how it was made.
The frames are segmented onto a white background. Sources use the offline segmentation (`<config>-seg`), targets the real-time one (`<config>-segrt`).

## koch-laptop

![contact sheet](contact_sheet_koch-laptop.png)

Contact sheet: [contact_sheet_koch-laptop.pdf](contact_sheet_koch-laptop.pdf). Rows: the original frame, the offline segmentation, the real-time segmentation (targets only), the labels.

| | |
|---|---|
| Pack, camera | `ProprioTransfer/koch-pickplace-lego`, `laptop`; segmented: `ProprioTransfer/koch-pickplace-lego-seg`, `video_laptop_offline.mp4`, `video_laptop_realtime.mp4` |
| Labels regressed | L1 |
| Offline segmenter | SAM 3.1 (prompt "robot arm") |
| Real-time segmenter | own YOLO26 student (on SAM 3.1 labels); validation IoU with SAM 3.1: 0.75 |
| Speed, ms/frame (study, shared GPU) | median background 4, U-Net of the AL5D 4, YOLO26 of the AL5D 14, SAM 3.1 825 |
| AL5D YOLO26 vs SAM 3.1 (IoU) | 0.21 |
| Ridge on frozen VGG-19, normalized RMSE | original 0.305, offline-segmented 0.113 (helps) |
| Models (not in git) | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models/koch-laptop` |

## Files

- `train_student_koch-laptop.sh`: the labels and the training of the real-time student; `student_koch-laptop/`: its split, its SAM 3.1 settings and its training summary.
- `build_segmented_pack.sh`: the segmented pack of the night (B5).

The scripts call the shared code in `src/_experimental/_2026_11_robot_segmentation` (the CLI) and `src/_experimental/_2026_12_07_proprio_transfer` (`build_segmented_packs.py`, `segmentation_choice.yaml`). They default to the paths of Norris (`FLOWS`, `DEMOPACKS`, `BERRYPICKER`).
