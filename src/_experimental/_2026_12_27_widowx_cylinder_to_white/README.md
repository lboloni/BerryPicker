# WidowX 250s in Gazebo: put the red cylinder on the white area

Pick up a red foam cylinder from the table and put it on a white area. Demonstrations are made by a human with the gamepad, or by a program that cheats: it uses the true pose of the cylinder from the simulator.

- **Cylinder**: diameter 28 mm (half of the gripper opening), height 1 inch, 5 g. The foam does not deform.
- **White area**: 8 x 8 inches, center at x 0.30, y 0.13 (meters, frame of the robot base).
- **Start**: the cylinder at a random place beside the area, x 0.24 to 0.36, y -0.15 to -0.03.
- **Success** (checked by the program only): the whole cylinder is on the area, on the table, and not held.

Everything runs in the `humble` container, with the ROS environment (`src/robot/widowx/INSTALL-WIDOWX.md`).

## The simulator

```bash
python src/robot/widowx/simulation/run_gazebo.py --world src/_experimental/_2026_12_27_widowx_cylinder_to_white/cylinder_on_white_area.world
```

Do not replace the cylinder in a running simulator, Gazebo can crash; restart it.

## With the gamepad

In `src/demonstration/Collect_Demonstration.ipynb` select `run = "xbox_gazebo_widowx_cylinder"`. The notebook puts the cylinder at a random place before every demonstration. Point the gripper down (D-pad up, about 3 s) and wait about a second after closing it.

## With the program

Stop the recording of the notebook first; only one program can control the arm.

```bash
python src/_experimental/_2026_12_27_widowx_cylinder_to_white/collect_scripted.py --episodes 10 --first-seed 1
```

One demonstration for each seed; the seed gives the start of the cylinder and its place on the area. `pick_place_controller.py` goes through the phases over, down, grasp, lift, carry, lower, release, away. If it loses the cylinder it starts again, and it stops with an error if the cylinder is not on the area after `max_attempts`, or if a pose cannot be reached.

- The gripper points at 1.50 rad, not exactly down, where the inverse kinematics is singular, and away from the base, so that forearm_roll and wrist_rotate stay at 0.
- The place on the area stays 3 cm inside the safe area: the cylinder follows the gripper late, so the correction for it goes past the goal.

Test: `python -m pytest src/_experimental/_2026_12_27_widowx_cylinder_to_white/test_pick_place_controller.py`

## With the real arm

Start the driver of the arm (`src/demonstration/HOWTO-DEMONSTRATION.md`, "Real-world WidowX") and select `run = "xbox_widowx_cylinder"` in the notebook. Put the cylinder and the white area by hand. The safe area of the machine must reach down to the table. The two fixed cameras record; the pose of the cylinder, `held` and `object_start` are not recorded.

## What is recorded in Gazebo

- Metadata `object_start`: the start of the cylinder; with the program also `seed`.
- Annotation `cylinder` of every step: `pose` (the true pose, meters and radians, frame of the robot base), `held` and `age` (s). `held` is true when the two fingers push the cylinder from opposite sides; it may still stand on the table.
- Annotation `pick_place`, with the program only: the phase, the attempt and the goal.

## Image sets

The same moments of the task in six framings, one image for each step (`views/`):

- A: the fixed camera, as in the demonstrations
- B: fixed crop with the movement range of the robot
- C: fixed crop with the white area and all the positions of the cylinder
- D: moving crop centered on the cylinder, from its true pose
- E: moving crop centered on the gripper, from its true pose
- F: camera on the wrist

B to E are cut from a second camera at the place of A, with 2048x2048 pixels. The images of the sets are 256x256. The crops of B and C are measured on the 20 scripted demonstrations.

```bash
cd src/_experimental/_2026_12_27_widowx_cylinder_to_white/views
python run_gazebo_views.py --no-gazebo-gui                           # instead of run_gazebo.py
python capture_views.py --out <directory> --episodes 5               # does the task and records, about 40 s for each
python make_views.py --recordings <directory> --sheet <path>         # the sets and the contact sheet; no ROS needed
```

The directory must be new. The recordings do not go into the demonstrations.

Every image which the simulator renders is saved. If one is missing at the end of an episode, `capture_views.py` stops with an error and the episode has no `poses.json`, so it cannot be used. Test: `python -m pytest test_capture_views.py`, in `views/`.

## Exp/runs

In `data/expruns`:

- `demonstration/widowx_cylinder_on_white_area_gazebo`: the gamepad demonstrations
- `demonstration/widowx_cylinder_on_white_area_gazebo_scripted`: the demonstrations of the program
- `demonstration/widowx_cylinder_on_white_area_real`, `demonstration_collector/xbox_widowx_cylinder`: the real arm
- `demonstration_collector/xbox_gazebo_widowx_cylinder`, `demonstration_collector/automove_gazebo_widowx_cylinder`: the recipes
- `demonstration/widowx_cylinder_on_white_area_gazebo_views`, `demonstration_collector/automove_gazebo_widowx_cylinder_views`: for the image sets, one step for each image of the camera (`tick_on`)
- `automove/widowx_cylinder_on_white_area_00`: the settings of the program
- `controllers/gazebo_red_cylinder`: the topics of the cylinder

The safe area must reach down to the table (z from 0.018); it is in the settings of the machine.

## Demopacks

- `widowx-cylinder-white-area-scripted`: 20 demonstrations of the program, seeds 1 to 20, 2629 steps, one camera
