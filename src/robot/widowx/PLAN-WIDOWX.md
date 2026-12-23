# PLAN: the WidowX 250s robot

What is still to be done for the Interbotix **WidowX 250s** (`robot/widowx`). The implemented system is described in `DESIGN-WIDOWX.md`; when an item here is implemented, its description moves there.

**Status (2026-12-23):** the safe area is implemented; its limits for the real table are missing.

| | Item | State |
|---|---|---|
| §1 | Limits of the safe area on the real table | to be measured |
| §2 | Checks on the real robot | the gamepad should wait for §1 |
| §3 | Smaller items | ideas, not decided |

## 1. Limits of the safe area on the real table

The safe area is implemented and tested in Gazebo (`DESIGN-WIDOWX.md` §11), but the real robot has no limits yet: `safe_area` is null for `position_controller_wx250s_00`, so there is **no protection**, only a warning at the start.

1. Measure on the table how far the end effector may go on each side, and how low, with room for the fingertips when the gripper is tilted.
2. Write the limits to `settings/experiment-config/glassy/robot_widowx/position_controller_wx250s_00_sysdep.yaml` (Lotzi-Projects), in the form of `position_controller_gazebo_wx250s_00_sysdep.yaml` next to it. The numbers in that file are an example for the simulation.
3. Check on the robot, at half speed, hand on the power switch: each side slowly, the table last.

## 2. Checks on the real robot

On glassy, hand on the power switch. Start and stop are already tested (`DESIGN-WIDOWX.md` §8, §10.6).

1. **Automove**: one episode of `automove_widowx_cameras` with half velocities, with the workspace of the automove clear.
2. **Gamepad**, after §1: `xbox_widowx_cameras`, every control gently, including the D-pad; then an infeasible step near full stretch (skipped with a rumble, `DESIGN-WIDOWX.md` §4.2). The real arm lags behind its commands, which Gazebo does not show, so check that the 10 % speed margin is enough.

## 3. Smaller items

- **Safe area for the WidowX AI**: the wrapper (`robot/safe_area.py`) fits its controller, except for the leader arm, which sends joints.
- **Home button from far away**: it asks for the whole way in one step and is refused. It could move the target a small step per tick towards the starting pose (`move_pose_towards`), until it arrives or a stick is moved.
- **Failed USB camera**: `CameraController.update` skips a failed read and keeps the last image, so a camera that fails during a collection is recorded as a frozen image. It should raise after a time without a new image, like `max_frame_age` of the ROS cameras.
- **ROS 2 Jazzy**: ROS 2 Humble is end of life in May 2027; see "Longer term" in `INSTALL-WIDOWX.md`.
