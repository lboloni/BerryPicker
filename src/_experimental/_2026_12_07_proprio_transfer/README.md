# Experimental code for the ProprioTransfer paper (`_2026_12_07_proprio_transfer`)

Experimental code for the paper *Transfer Proprioception Across Embodiments*, which the group plans to submit to Robotics and Autonomous Systems (paper repository: `lboloni/paper-RAS2027-ProprioTransfer`).

**The current designs (2026-12-09)** are in the paper repository, `design/`: `DESIGN-Datasets.md`, `DESIGN-Methods.md`, `DESIGN-Transfers.md`, `DESIGN-Distance.md`. The plan of the next runs on Norris is `design/PLAN-Norris-2026-12-09.md` there, with `design/PLAN-SegmentedDatasets.md`; its new code goes into `src/_experimental/_2026_12_10_norris_runs/`. Neither has run yet. The `PLAN-Norris.md` of this directory is the earlier plan, of the night of 2026-12-07; it ran.

**The design this directory was written for:** `design/historic/DESIGN-RedesignedPaper-Cluj-2026-12.md` in the paper repository, from the whiteboard meeting of 2026-12-07. It has two steps:
1. datasets with the pose in several representations: motor commands, joint angles, robot-specific IK parameters, end-effector pose;
2. the search for a convincing positive result: an encoder trained on one robot that beats, on another robot, the random and average guesses, a generic pretrained encoder with a random projection, and an encoder trained on only about 100 target poses.

**Related code, not in this directory:**
- `src/visual_proprioception/transfer/`: the transfer flows behind the paper's current results (`DESIGN-Transfer.md`);
- `src/_experimental/_2026_11_robot_segmentation/`: robot segmentation, a candidate for Step 2;
- `src/_experimental/_2026_11_domain_randomization/`: segmented learning against domain randomization.

## Contents

- `al5d_ee_pose.py`: the end-effector pose of the AL5D (x, y, z, roll, pitch, yaw, as in `WidowXPose`, plus the gripper on [0, 1], in metres and radians), computed from the six recorded fields of `RobotPosition`. `ee_pose` is the closed form for one position, and `ee_vector` the same for an N×6 array. `ee_pose_by_fk` computes the pose through the joint angles, as a check. `ee_bounds` gives the range of each field over `POS_MIN`/`POS_MAX`. It does not import BerryPicker.
- `test_al5d_ee_pose.py`: its tests. Run them from the BerryPicker root with
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <venv>/bin/python -m pytest src/_experimental/_2026_12_07_proprio_transfer`

- `contact_sheet.py` and `ContactSheet_Robots.ipynb`: one contact sheet per robot. Each sheet shows sample frames in different poses, each with its position at the four levels L0–L3. The notebook reads the packs in `<demopacks_path>/ProprioTransfer` (described in that directory's `README.md`). Set `output_dir` to save the sheets as PDF and PNG.

- `ranges.py` and `Ranges.ipynb`: for each robot and level, the range in which every position component moves. A component is flagged static or narrow when its 1st–99th percentile span falls below a per-unit tolerance. The module also has the constant baselines (the mean or the median of the regressor training data), with their test RMSE and the fraction of test frames outside the training range. The notebook is organized like the contact sheet: one figure and one table per robot, then a summary. `test_ranges.py` holds the tests.

- **Self visual proprioception** (`PLAN-SelfVisualProprioception.md`): for every robot, camera and representation level, the proprioception-tuned VGG-19 and ViT (latent 128) against the mean and median baselines.
  - `annotate_levels.py` adds the computed AL5D levels (`al5d-l3-ee-pose`, `al5d-l1-geometric`) to the packs;
  - `make_level_runs.py` writes the `robot_levels` exp/runs, one per (pack, level);
  - `selfvp_flow.py` is the generator of the flow, `Flow_SelfVisualProprioception.ipynb` the flow, and `Compare_SelfVP.ipynb` the comparison;
  - `test_selfvp.py` holds the tests.

  The smoke test passed on szenes (`BerryPicker-Flows/SelfVP_smoke_00`).
- **Segmentation** (`segmentation_study.py`, `Segmentation_ContactSheets.ipynb`): the segmenters of `_2026_11_robot_segmentation` applied to every configuration. They are the median background, the U-Net and the YOLO26 trained on the AL5D, and SAM 3.1. The notebook shows contact sheets of the original and the segmented frames, the agreement with SAM 3.1, and the usefulness for proprioception (ridge regression on frozen VGG-19 features, on the robot itself and from sim to real). The saved run covers `al5d-real` and `al5d-oct-sim` only.
- `check_access.py`: the first step on Norris. It checks the repositories, the packages, the GPU, the pack zip, the disk, and the internet locations of the datasets and the models (Hugging Face, PyTorch, Ultralytics, PyPI), and writes `check_access.json`.
- `PLAN-Norris.md`: the plan of the night of 2026-12-07 on Norris. It ran; the report is `results/NIGHT-REPORT-2026-12-08.md` in the paper repository. The code of that night (the transfers, R1, B4 and the segmentation variants in `selfvp_flow.py`) is still uncommitted on Norris; the new plan commits it in its phase 0. It covered:
  - the segmentation of every robot and the segmented packs;
  - the self study with and without segmentation, with all the baselines;
  - the five most promising transfers between robots, marked when they beat the generic encoder.

**Status (2026-12-07):**
- The conversion is implemented, and the tests pass.
- The constants in `AL5DGeometry` are not yet measured on the arm: the tool length, the height of the shoulder axis, the level `wrist_rotation`, and the sign of the heading.
- The verification on the real arm and on recorded demonstrations has not been done.
