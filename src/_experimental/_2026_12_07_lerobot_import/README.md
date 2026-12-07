# Importing LeRobot datasets (`_2026_12_07_lerobot_import`)

A separate project: it converts datasets of the LeRobot format (v3.0) from the Hugging Face Hub into BerryPicker demonstration packs. The plan is Part A of `src/robot/so101/PLAN-LeRobot.md`.

It reads the format directly and needs neither the `lerobot` library nor its pinned torch. Its dependencies are `huggingface_hub`, `pyarrow` and `av` (PyAV, which decodes AV1), all installed in the BerryPicker venv. Only `to_video.py` imports BerryPicker.

## Files

- `lerobot_dataset.py`, `LeRobotDataset`: it reads the metadata, the episode table and the joint values, and decodes the frames of chosen episodes from the concatenated videos. `download` fetches a dataset from the Hub.
- `to_demopack.py`, `convert`: one demonstration per episode, with:
  - the frames resampled to `fps` and resized to 256×256;
  - `observation.state` as `joint-position`, and the LeRobot `action` as `lerobot-action`;
  - optionally, the frames at rest dropped (`min_change`, like `record_only_movement`);
  - the pack yaml with a `source` block that records the dataset, the episodes and the units.
- `to_video.py`, `pack_to_video`: stores the pack as video with BerryPicker's `Demonstration.move_to_video` and deletes the jpgs.
- `Import_LeRobotDataset.ipynb`: the whole import (download, convert, video, check, delete the download), with its parameters in the first cell.
- `test_to_demopack.py`: tests.

## Imported so far

| Pack | Dataset | Episodes | Frames | Cameras | Notes |
|---|---|---|---|---|---|
| `ProprioTransfer/so101-svla-pickplace` | `lerobot/svla_so101_pickplace` (50 episodes, 11,939 frames at 30 fps) | all 50 | 3,058 | `side`, `up` | 10 fps, frames at rest dropped (`min_change` 0.5), 15 MB as video |

Imported on 2026-12-07; the download was deleted after the check.
- **Units:** the joints are in LeRobot's normalized units (arm joints in [−100, 100], gripper in [0, 100]), not in degrees.
- **Robot type:** the dataset names its robot `so100_follower`, although it is an SO-101.
- **The split:** the test episodes (40–49) place the object elsewhere. 39% of their `shoulder_pan` values and 32% of their `wrist_roll` values lie outside the training range (see `Ranges.ipynb`).
