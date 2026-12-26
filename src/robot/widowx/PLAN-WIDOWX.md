# PLAN: the WidowX 250s robot

What is still to be done for the Interbotix **WidowX 250s** (`robot/widowx`). The implemented system is described in `DESIGN-WIDOWX.md`; when an item here is implemented, its description moves there.

**Status (2026-12-26):** the safe area is implemented; on the real arm it has starting limits, not yet measured on the table.

| | Item | State |
|---|---|---|
| §1 | Limits of the safe area on the real table | starting values set, to be measured |
| §2 | Checks on the real robot | the gamepad should wait for §1 |
| §3 | Smaller items | ideas, not decided |
| §4 | Simulation: from Gazebo Classic to MuJoCo | planned, nothing implemented |

## 1. Limits of the safe area on the real table

The safe area is implemented and tested in Gazebo (`DESIGN-WIDOWX.md` §11), and the real robot on glassy has starting limits (2026-12-26): x 0.20-0.40, y ±0.17, z 0.10-0.34, around the workspace of the random movements. They are not measured on the table, and no refusal has been tried on the real arm. On other machines `safe_area` is null: **no protection**, only a warning at the start.

1. Measure on the table how far the end effector may go on each side, and how low, with room for the fingertips when the gripper is tilted.
2. Correct the limits in `settings/experiment-config/glassy/robot_widowx/position_controller_wx250s_00_sysdep.yaml` (Lotzi-Projects).
3. Check on the robot, at half speed, hand on the power switch: each side slowly, the table last.

## 2. Checks on the real robot

On glassy, hand on the power switch. Start and stop are already tested (`DESIGN-WIDOWX.md` §8, §10.6).

1. **Motion test**: `src/demonstration/widowx_motion_test.py`, soft start, 6 cm to the front and back, soft stop, recorded with both cameras. The first run on the real arm (2026-12-26) sank to the table (`DESIGN-WIDOWX.md` §8). Fixed; the second run passed (x 0.293 to 0.352 and back to 0.308, z 0.184 to 0.190).
2. **Automove**: one episode of `automove_widowx_cameras` with half velocities, with the workspace of the automove clear.
3. **Gamepad**, after §1: `xbox_widowx_cameras`, every control gently, including the D-pad; then an infeasible step near full stretch (skipped with a rumble, `DESIGN-WIDOWX.md` §4.2). The real arm lags behind its commands, which Gazebo does not show, so check that the 10 % speed margin is enough.

## 3. Smaller items

- **Safe area for the WidowX AI**: the wrapper (`robot/safe_area.py`) fits its controller, except for the leader arm, which sends joints.
- **Home button from far away**: it asks for the whole way in one step and is refused. It could move the target a small step per tick towards the starting pose (`move_pose_towards`), until it arrives or a stick is moved.
- **Failed USB camera**: `CameraController.update` skips a failed read and keeps the last image, so a camera that fails during a collection is recorded as a frozen image. It should raise after a time without a new image, like `max_frame_age` of the ROS cameras.
- **ROS 2 Jazzy**: ROS 2 Humble is end of life in May 2027; see "Longer term" in `INSTALL-WIDOWX.md`.

## 4. Simulation: from Gazebo Classic to MuJoCo

### 4.1 The issue

The simulation runs in Gazebo Classic 11, which has been [end of life since January 2025](https://discourse.openrobotics.org/t/gazebo-classic-11-has-reached-end-of-life/48458), as its window says at the start. It still works and can still be installed, so this is not urgent, but:

- it gets no more fixes, including security fixes;
- it ties the simulation to ROS 2 Humble (Ubuntu 22.04), itself end of life in May 2027 (§3), so it has to be replaced before the move to Jazzy.

### 4.2 What Gazebo does for us

Less than it seems. The robot that BerryPicker controls in the simulation is the Interbotix SDK simulator (`xs_sdk_sim`, `wx250s_sdk`):

```
PositionController -> xs_sdk_sim -> /wx250s_sdk/joint_states -> bridge -> Gazebo -> camera image topic
```

The bridge copies the joint positions into Gazebo, which shows the arm and renders the camera. Nothing goes back from Gazebo to the controller. A replacement therefore needs only the joint states as input and the image topic as output; `PositionController`, the gamepad, the automove and the safe area do not change.

### 4.3 Options

| Option | For | Against |
|---|---|---|
| **MuJoCo** (chosen) | Maintained. Already used in BerryPicker for the WidowX AI (`robot/wxai/simulation`). [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) has the arm (`trossen_wx250s`, BSD-3-Clause), with the joint names of our bridge. | New scene and camera; one more dependency in the ROS venv. |
| **New Gazebo**: Fortress, [paired with Humble](https://gazebosim.org/docs/all/migrating_gazebo_classic_ros2_packages/); Harmonic with Jazzy | Closest to the present setup. | The arm, its controllers and the camera have to be ported by us: the [Interbotix simulation package](https://docs.trossenrobotics.com/interbotix_xsarms_docs/ros2_packages/simulation_configuration.html) is documented only for Gazebo Classic. Tied to the ROS version. |
| **Isaac Sim** | The most realistic images. | Heavy to install and maintain, more than testing the control needs. |
| **Stay with Gazebo Classic** | No work. | §4.1. |

### 4.4 Benefits of MuJoCo

- **No end-of-life component** in the simulation, and nothing in it that depends on the ROS version, which makes the move to Jazzy easier.
- **One simulator** for the WidowX 250s and the WidowX AI, instead of two to install and learn.
- **Simpler to start:** a Python package and one program, instead of Gazebo with its controllers, camera plugin and spawned models.
- **Rendering without a window** (EGL), for tests and for machines without a display.
- **Easier variation of the scene:** objects, cameras, light and colours can be changed from Python, useful for demonstrations with varied scenes.
- **After step 2, grasping with contact** and simulated episodes that can be repeated exactly and run faster than real time.

### 4.5 Step 1: replace Gazebo, keep the Interbotix simulator

```
PositionController -> xs_sdk_sim -> /wx250s_sdk/joint_states -> run_mujoco.py -> camera image topic
```

- `simulation/scene_wx250s_berrypicker.xml`: floor, light, the Menagerie arm, and a camera with the position, field of view (60°) and size (512 x 512) of `fixed_camera.sdf`.
- `simulation/run_mujoco.py`: launches `xs_sdk_sim` as `run_gazebo.py` does; writes the received joint positions to the position actuators and steps the physics in real time; publishes the image at 10 Hz (reliable QoS); shows the MuJoCo viewer, unless started headless.
- The topic stays `/berrypicker/gazebo/camera_0/image_raw`, so the recipes and bindings work unchanged. It is renamed when Gazebo is removed.
- `mujoco` is added to the ROS venv (Python 3.10), with a checkout of the Menagerie, described in `INSTALL-WIDOWX.md`.

**Limit:** as with Gazebo now, the controller does not feel contact: if the gripper is blocked, the reported position is still that of `xs_sdk_sim`.

**To check first:**
1. A current `mujoco` installs in the ROS venv without changing numpy 1.26, and its viewer and EGL rendering work inside the distrobox container.
2. The Menagerie model has the same joint zeros, directions and end-effector position as the Interbotix model: compare the forward kinematics in several poses.

**Tests**, the same as in Gazebo:
1. `automove_gazebo_widowx_gazebo_cameras`: a full episode, no repeated frame, arm parked at the end.
2. Scripted gamepad: full stretch, roll past ±180°, the six sides of the safe area.
3. The camera image next to the Gazebo one, for the same pose.

When these pass, Gazebo (`run_gazebo.py`, the bridge, `fixed_camera.sdf`) is removed and the topic, recipes and bindings are renamed. Until then both work.

### 4.6 Step 2, optional: MuJoCo as the robot

Only if the simulation has to include grasping. MuJoCo replaces `xs_sdk_sim` too, so that the measured joints come from the physics, as `MujocoTrossenArmDriver` does for the WidowX AI. `PositionController` already accepts a `bot`, so this could be a stand-in for the Interbotix `bot` (`arm`, `gripper`, `core`), without ROS.

It is a larger change: the stand-in needs its own inverse kinematics with the limit and speed checks of Interbotix (`DESIGN-WIDOWX.md` §4.1), and the friction and gripper force have to be tuned. It would not replace step 1 for testing the ROS side of the real robot.
