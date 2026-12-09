# Robot segmentation: Lynxmotion AL5D

What the night run on Norris (PLAN-Norris, 2026-12-08) used to segment this robot, and how it was made.
The frames are segmented onto a white background. Sources use the offline segmentation (`<config>-seg`), targets the real-time one (`<config>-segrt`).

## al5d-real

![contact sheet](contact_sheet_al5d-real.png)

Contact sheet: [contact_sheet_al5d-real.pdf](contact_sheet_al5d-real.pdf). Rows: the original frame, the offline segmentation, the real-time segmentation (targets only), the labels.

| | |
|---|---|
| Pack, camera | `ProprioTransfer/random-both-cameras-video`, `dev2`; segmented: `ProprioTransfer/random-both-cameras-video-seg`, `video_dev2_offline.mp4`, `video_dev2_realtime.mp4` |
| Labels regressed | L0-L3 |
| Offline segmenter | YOLO26 student of the AL5D |
| Real-time segmenter | YOLO26 student of the AL5D |
| Speed, ms/frame (study, shared GPU) | median background 4, U-Net of the AL5D 28, YOLO26 of the AL5D 28, SAM 3.1 321 |
| AL5D YOLO26 vs SAM 3.1 (IoU) | 0.85 |
| Ridge on frozen VGG-19, normalized RMSE | original 0.254, offline-segmented 0.219 (helps) |
| Models (not in git) | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models/al5d_dev2` |

## al5d-oct-sim

![contact sheet](contact_sheet_al5d-oct-sim.png)

Contact sheet: [contact_sheet_al5d-oct-sim.pdf](contact_sheet_al5d-oct-sim.pdf). Rows: the original frame, the offline segmentation, the real-time segmentation (targets only), the labels.

| | |
|---|---|
| Pack, camera | `ProprioTransfer/al5d-simandreal-random-video`, `dev039`; segmented: `ProprioTransfer/al5d-simandreal-random-video-seg`, `video_dev039_offline.mp4` |
| Labels regressed | L1-L3 |
| Offline segmenter | YOLO26 student of the AL5D |
| Real-time segmenter | none (a source only) |
| Speed, ms/frame (study, shared GPU) | median background 4, U-Net of the AL5D 18, YOLO26 of the AL5D 32, SAM 3.1 335 |
| AL5D YOLO26 vs SAM 3.1 (IoU) | 0.74 |
| Ridge on frozen VGG-19, normalized RMSE | original 0.231, offline-segmented 0.234 (about neutral) |
| Models (not in git) | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/segmentation_models/al5d_dev2` |

## Files

- `train_students.sh`: the U-Net and YOLO26 students of the AL5D (B4a); `students/`: their split and training summaries (best validation IoU with SAM 3.1: U-Net 0.90, YOLO26 0.90).
- `build_segmented_pack.sh`: the segmented pack of the night (B5).

The scripts call the shared code in `src/_experimental/_2026_11_robot_segmentation` (the CLI) and `src/_experimental/_2026_12_07_proprio_transfer` (`build_segmented_packs.py`, `segmentation_choice.yaml`). They default to the paths of Norris (`FLOWS`, `DEMOPACKS`, `BERRYPICKER`).
