# Robot segmentation: SO-101 (LeRobot svla_so101_pickplace)

What the night run on Norris (PLAN-Norris, 2026-12-08) used to segment this robot, and how it was made.
The frames are segmented onto a white background. Sources use the offline segmentation (`<config>-seg`), targets the real-time one (`<config>-segrt`).

## so101-side

![contact sheet](contact_sheet_so101-side.png)

Contact sheet: [contact_sheet_so101-side.pdf](contact_sheet_so101-side.pdf). Rows: the original frame, the offline segmentation, the real-time segmentation (targets only), the labels.

| | |
|---|---|
| Pack, camera | `ProprioTransfer/so101-svla-pickplace`, `side`; segmented: `ProprioTransfer/so101-svla-pickplace-seg`, `video_side_offline.mp4`, `video_side_realtime.mp4` |
| Labels regressed | L1 |
| Offline segmenter | SAM 3.1 (prompt "robot arm") |
| Real-time segmenter | own YOLO26 student (on SAM 3.1 labels); validation IoU with SAM 3.1: 0.84 |
| Speed, ms/frame (study, shared GPU) | median background 3, U-Net of the AL5D 3, YOLO26 of the AL5D 14, SAM 3.1 243 |
| AL5D YOLO26 vs SAM 3.1 (IoU) | 0.80 |
| Ridge on frozen VGG-19, normalized RMSE | original 0.203, offline-segmented 0.241 (hurts) |
| Models (not in git) | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models/so101-side` |

## Files

- `train_student_so101-side.sh`: the labels and the training of the real-time student; `student_so101-side/`: its split, its SAM 3.1 settings and its training summary.
- `build_segmented_pack.sh`: the segmented pack of the night (B5).

The scripts call the shared code in `src/_experimental/_2026_11_robot_segmentation` (the CLI) and `src/_experimental/_2026_12_07_proprio_transfer` (`build_segmented_packs.py`, `segmentation_choice.yaml`). They default to the paths of Norris (`FLOWS`, `DEMOPACKS`, `BERRYPICKER`).
