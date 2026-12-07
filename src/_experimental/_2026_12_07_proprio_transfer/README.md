# Experimental code for the ProprioTransfer paper (`_2026_12_07_proprio_transfer`)

Experimental code for the paper *Transfer Proprioception Across Embodiments*, which the group plans to submit to Robotics and Autonomous Systems (paper repository: `lboloni/paper-RAS2027-ProprioTransfer`).

**Design:** `design/DESIGN-RedesignedPaper-Cluj-2026-12.md` in the paper repository, from the whiteboard meeting of 2026-12-07. It has two steps:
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

**Status (2026-12-07):**
- The conversion is implemented, and the tests pass.
- The constants in `AL5DGeometry` are not yet measured on the arm: the tool length, the height of the shoulder axis, the level `wrist_rotation`, and the sign of the heading.
- The verification on the real arm and on recorded demonstrations has not been done.
