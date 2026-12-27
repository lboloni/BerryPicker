# WidowX 250s in Gazebo: put the black cylinder on the white area

Pick up a black foam cylinder from the table and put it on a white area. Demonstrations are made by a human with the gamepad, or by a program that cheats: it uses the true pose of the cylinder from the simulator.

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
- Annotation `cylinder` of every step: `pose` (the true pose, meters and radians, frame of the robot base), `held` and `age` (s). `held` is true when the two fingers push the cylinder from opposite sides; it may still stand on the table. The first 9 gamepad demonstrations do not have this annotation.
- Annotation `pick_place`, with the program only: the phase, the attempt and the goal.

## Exp/runs

In `data/expruns`:

- `demonstration/widowx_cylinder_on_white_area_gazebo`: the gamepad demonstrations
- `demonstration/widowx_cylinder_on_white_area_gazebo_scripted`: the demonstrations of the program
- `demonstration/widowx_cylinder_on_white_area_real`, `demonstration_collector/xbox_widowx_cylinder`: the real arm
- `demonstration_collector/xbox_gazebo_widowx_cylinder`, `demonstration_collector/automove_gazebo_widowx_cylinder`: the recipes
- `automove/widowx_cylinder_on_white_area_00`: the settings of the program
- `controllers/gazebo_black_cylinder`: the topics of the cylinder

The safe area must reach down to the table (z from 0.018); it is in the settings of the machine.

## Demopacks

- `widowx-cylinder-white-area-first-few`: 9 gamepad demonstrations, 10028 steps, one camera
- `widowx-cylinder-white-area-scripted`: 20 demonstrations of the program, seeds 1 to 20, 2672 steps, one camera
