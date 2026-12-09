# Robot segmentation: Unitree G1, left arm

What the night run on Norris (PLAN-Norris, 2026-12-08) used to segment this robot, and how it was made.
The frames are segmented onto a white background. Sources use the offline segmentation (`<config>-seg`), targets the real-time one (`<config>-segrt`).

## g1

![contact sheet](contact_sheet_g1.png)

Contact sheet: [contact_sheet_g1.pdf](contact_sheet_g1.pdf). Rows: the original frame, the offline segmentation, the real-time segmentation (targets only), the labels.

| | |
|---|---|
| Pack, camera | `ProprioTransfer/g1-left-arm-freeform`, `dev000`; segmented: `ProprioTransfer/g1-left-arm-freeform-seg`, `video_dev000_offline.mp4` |
| Labels regressed | L1 |
| Offline segmenter | SAM 3.1 (prompt "robot arm") |
| Real-time segmenter | none (a source only) |
| Speed, ms/frame (study, shared GPU) | median background 3, U-Net of the AL5D 14, YOLO26 of the AL5D 28, SAM 3.1 276 |
| AL5D YOLO26 vs SAM 3.1 (IoU) | 0.02 |
| Ridge on frozen VGG-19, normalized RMSE | original 0.066, offline-segmented 0.125 (hurts) |
| Models (not in git) | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models/g1` |

## Files

- `build_segmented_pack.sh`: the segmented pack of the night (B5).

The scripts call the shared code in `src/_experimental/_2026_11_robot_segmentation` (the CLI) and `src/_experimental/_2026_12_07_proprio_transfer` (`build_segmented_packs.py`, `segmentation_choice.yaml`). They default to the paths of Norris (`FLOWS`, `DEMOPACKS`, `BERRYPICKER`).
