# Design: the LeRobot SO-101 arm in BerryPicker

## Status and intent

**A proposal (2026-12-07). Nothing is implemented.**

This document plans the addition of the **SO-101** arm (TheRobotStudio and Hugging Face, driven by the LeRobot library) as a robot embodiment in BerryPicker. It is the fifth BerryPicker robot with a controller: the AL5D, the WidowX 250s and the WidowX AI have controllers, while the Franka, the G1 and the Inspire hand exist only as imported data. The SO-101 gets the same functionality as the WidowX AI:

- a position controller for the **real arm**;
- a strict headless **simulated controller** without dependencies;
- a **MuJoCo simulation** with rendered cameras;
- demonstration collection with the Xbox controller and AutoMove, and, as for the WidowX AI, with the **SO-101 leader arm**;
- expruns, tests, a verification notebook and install notes.

There is one addition with no counterpart for the other robots: an **importer of LeRobot datasets**. Hundreds of SO-100/SO-101 recordings are on the Hugging Face Hub in the LeRobot format. They are a direct source of new robot data for visual proprioception and for the ProprioTransfer paper.

The guiding rule is the one of `robot/wxai/PLAN-WXAI.md`: mirror `src/robot/wxai` file by file. The MuJoCo driver imitates the API of the hardware driver, so the same position controller runs on the real arm and in simulation.

## What exists on the web (searched 2026-12-07)

| What | Where | Notes |
|---|---|---|
| The driver | [`lerobot.robots.so_follower`](https://github.com/huggingface/lerobot/tree/main/src/lerobot/robots/so_follower) (`SOFollower`, `SOFollowerRobotConfig`, registered as `so101_follower` and `so100_follower`) | Apache-2.0. Six Feetech STS3215 servos on one serial bus (`FeetechMotorsBus`), IDs 1–6. |
| The leader arm | `lerobot.teleoperators` (`so101_leader`) | The same servos, read with the torque off. |
| Installation and setup | [LeRobot SO-101 docs](https://huggingface.co/docs/lerobot/en/so101) | `pip install 'lerobot[feetech]'`; `lerobot-setup-motors` assigns the IDs (new motors all have ID 1); `lerobot-calibrate` writes a calibration file per arm `id`. |
| Kinematics | `lerobot.model.RobotKinematics` (placo, from the URDF), used by `robot_kinematic_processor.py` for end-effector control | An optional dependency. |
| URDF and MJCF | [TheRobotStudio/SO-ARM100, `Simulation/SO101`](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101) | Apache-2.0. `so101_new_calib.xml`, `so101_new_calib_camera.xml`, `scene.xml`, URDFs, meshes. STS3215 actuator parameters from Open Duck Mini. |
| Isaac Lab / LeIsaac | [LeIsaac](https://huggingface.co/docs/lerobot/envhub_leisaac), [Isaac Lab SO-101 tutorial](https://docs.nvidia.com/isaaclab/resources/sim-2-real-deployment-of-policies-trained-in-isaac-lab/so-101-keyboard-typing-with-isaac-lab), [isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101) | Isaac Sim; needs Linux and an NVIDIA GPU. Tasks: pick orange, lift cube, clean table, fold cloth. |
| Community MJCF | [RoboVerse MJCF of the SO-ARM100](https://huggingface.co/datasets/RoboVerseOrg/roboverse_data/blob/main/robots/Siasun_SO-ARM100/mjcf/README.md) | The SO-100, not the SO-101. |
| ROS 2 | [so101_ws](https://j3soon.github.io/ros2-essentials/so101-ws), [SO-ARM100-101-Parallel-Gripper](https://raw.githubusercontent.com/roboninecom/SO-ARM100-101-Parallel-Gripper/main/simulation/mujoco/README.md) (MuJoCo through ros2_control) | Not needed; BerryPicker does not use ROS for this robot. |

ManiSkill, Genesis and gym_hil turned up no SO-101 model; gym_hil is the Franka.

**The simulator chosen: MuJoCo with the TheRobotStudio MJCF.** It runs on the Mac without a GPU. It is the simulator the WidowX AI already uses in BerryPicker (`robot/wxai/simulation`), and its license allows the model to be used directly. Isaac Lab / LeIsaac is listed under "Later", for large-scale training on a Linux GPU machine.

**Facts that shape the design:**
- **`SOFollower` API:** `connect(calibrate=True)`, `get_observation()` and `send_action(action)` exchange dictionaries with the keys `shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos` and `gripper.pos`. The observation also carries the images of LeRobot's own cameras.
- **Units:** with `use_degrees=True` (the default) the five arm joints are in degrees; with `False` they are on [−100, 100]. The gripper is on [0, 100], 0 closed and 100 open.
- **Motion:** `send_action` sets a position goal and returns at once. There are no trajectories and no `moving_time`. `max_relative_target` clips each step for safety.
- **The MJCF uses the "new calibration":** the zero of each joint is the middle of its range, in radians. The joint ranges are:

  | Joint | Range (rad) |
  |---|---|
  | shoulder_pan | ±1.92 |
  | shoulder_lift | ±1.75 |
  | elbow_flex | ±1.69 |
  | wrist_flex | ±1.66 |
  | wrist_roll | −2.74…2.84 |
  | gripper | −0.17…1.75 |

  The model has position actuators (`kp` ≈ 998). The mapping from LeRobot degrees to MJCF radians (offset and sign per joint) must be checked (Phase 0).

## Phase 0: verify before writing code

1. **The hardware.** Which arms do we have (follower, leader, or both), where are they, and on which machine will they run? On the Mac the bus is `/dev/tty.usbmodem…`.
2. **The install into the existing BerryPicker venv** (`~/Documents/Develop/VirtualEnvs/BerryPicker`; no new environment). `lerobot` pins versions of `torch` and other libraries. Check with `pip install --dry-run 'lerobot[feetech]'` that it does not change BerryPicker's torch.
   - **If it conflicts,** do not install `lerobot`. Install only `feetech-servo-sdk` (the `scservo_sdk` that LeRobot uses), and copy the small part of `lerobot/motors/feetech` that we need under `robot/so101/feetech/`, with its Apache-2.0 header.
   - The controller hides this choice behind one driver interface (Phase 2).
3. **The calibration.** `lerobot-calibrate --robot.type=so101_follower --robot.id=<id>` writes a JSON file under `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/`. Record its path in the exprun (`calibration_id`), and keep a copy with the machine's settings.
4. **The joint conventions.** Put the real arm in the middle of its range and in the extended pose, and read `get_observation()`. Compare with the MJCF joint values that put the model in the same poses. This fixes, per joint, the offset and the sign between LeRobot degrees and MJCF radians, and the map of the gripper from [0, 100] to [−0.17, 1.75] rad.
5. **The read and write rate.** Time `get_observation()` and `send_action()` in a loop. LeRobot records at 30 fps; our demonstrations tick at 10 fps.

## Phase 1: position, pose, command, motion helpers and the strict simulator

```text
src/robot/so101/
  __init__.py
  position.py                        SO101Position, SO101Pose, SO101Command
  kinematics.py                      SO101Kinematics: FK and damped least-squares IK on the MJCF
  move.py                            move_towards, move_pose_by, move_pose_by_clamped, move_pose_towards
  simulated_position_controller.py   SimulatedPositionController
```

**Two representations, as the ProprioTransfer redesign needs** (L1 and L3 of `DESIGN-RedesignedPaper-Cluj-2026-12.md` in the paper repository):
- **`SO101Position`** is the joint vector: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll` in degrees, and `gripper` on [0, 100]. These are LeRobot's units, so that our recordings and imported LeRobot datasets have the same shape.
  - It is a subclass of the `JointPosition` base class (`robot/joint_position.py`), like `FrankaPosition` and `G1ArmPosition`, with `POS_DEFAULT`, `POS_MIN` and `POS_MAX` from the exprun.
  - It is registered in `robot/position_factory.py` as `"so101"`, with `action_key: joint-position`.
- **`SO101Pose`** is the end-effector pose `x, y, z, roll, pitch, yaw` in metres and radians, the same fields as `WidowXPose` and `WXAIPose`, used by the Xbox and AutoMove controllers.
  - The SO-101 has only 5 arm joints, so not every 6-D pose is reachable. Like the WidowX 250s, the IK may miss the roll or the yaw. `can_reach` reports the residual error, and a tolerance in the exprun decides.

**`SO101Command`**: a pose or a joint target, plus the gripper value on [0, 100]. The recorded action has two parts:
- `joint-position`: the measured joints, the label for proprioception;
- `so101-command`: the command.

**`SO101Kinematics`**: forward and inverse kinematics on the MuJoCo model (`mj_kinematics`, damped least-squares IK), as `robot/wxai/kinematics.py` does. It runs without the simulation and without placo.

**`SimulatedPositionController`**: a copy of the WidowX AI one. There is no physics: the position jumps to the target. It is the default in tests.

Tests in `src/test/robot/so101/`:
- `test_so101_position.py`: normalization round trip and limits;
- `test_so101_kinematics.py`: FK of the zero pose, IK round trip on a grid;
- `test_so101_simulated_controller.py`.

## Phase 2: the real robot controller

```text
src/robot/so101/
  driver.py              SO101Driver: the thin interface used by the controller
  position_controller.py PositionController
```

**`SO101Driver`** wraps `lerobot.robots.so_follower.SOFollower`, or the copied Feetech bus if Phase 0 rules lerobot out. It has the methods:
- `connect()`, `disconnect()`;
- `read_joints() -> dict`;
- `write_joints(dict)`;
- `torque(on)`.

LeRobot's own cameras are not used (`cameras={}`); BerryPicker's camera participants record the images.

**`PositionController`** has the same interface as `robot/wxai/position_controller.py`:
- `start_robot` connects and reads the current joints.
- `get_position`, `get_state`, `move(command, moving_time, blocking)`, `move_joint_positions`, `can_reach`, `go_home`.
- `moving_time` becomes a linear interpolation of the joint goals, sent at the tick rate, because the servos have no trajectory mode. `max_relative_target` stays on as a second safety limit.
- Cartesian targets go through `SO101Kinematics`, then to joint goals.
- `POSE = SO101Pose` and `COMMAND = SO101Command` as class attributes, the mechanism that makes the Xbox and AutoMove controllers robot independent (`PLAN-WXAI.md`, Phase 4).

**Exprun** `data/expruns/robot_so101/position_controller_so101_00.yaml`:
- `robot_name: so101`, `controller_type: position_controller`, `action_key: joint-position`;
- `port`, `calibration_id`, `use_degrees: true`, `max_relative_target`;
- `JOINTS`, `POS_DEFAULT`/`POS_MIN`/`POS_MAX` (degrees), `POSE_DEFAULT`/`POSE_MIN`/`POSE_MAX` (metres, radians);
- `ik_tolerance`, `home`.

## Phase 3: MuJoCo simulation with cameras

```text
src/robot/so101/
  simulation/
    __init__.py
    mujoco_driver.py                 MujocoSO101Driver: the SO101Driver interface on the MuJoCo model
    scene_so101_berrypicker.xml      a table and the fixed cameras; the arm is attached at robot_mount
```

- **The model.** Clone TheRobotStudio/SO-ARM100 next to BerryPicker, as Conv-VAE-PyTorch and `trossen_arm_mujoco` are. The exprun points to `Simulation/SO101/so101_new_calib.xml`; the model is not copied into BerryPicker.
- **`MujocoSO101Driver`** imitates `SO101Driver`, as `MujocoTrossenArmDriver` imitates `TrossenArmDriver`. `write_joints` sets the position actuators, after the LeRobot-to-MJCF mapping of Phase 0. `read_joints` returns the joint positions in LeRobot units. The physics advances in `advance(dt)`, driven by the demonstration tick, so recordings are deterministic. The `PositionController` of Phase 2 runs on it unchanged.
- **The runtime and the cameras are shared with the WidowX AI.** `robot/wxai/simulation/mujoco_runtime.py` is robot independent except for two things: it imports `model_path` from `robot.wxai.kinematics`, and it attaches the body `base_link`. Move it to `robot/mujoco_runtime.py`, with the model path and the base body taken from the exprun (`robot_model`, `robot_base_body`), and leave a re-export in `robot/wxai/simulation`. `MujocoCameraParticipant` is then the same for both robots. This is the only change to existing WidowX AI code, and its tests must pass unchanged.
- **Exprun** `position_controller_mujoco_so101_00.yaml`: the same fields, plus `scene`, `robot_model`, `robot_base_body`, `physics_timestep`, `ik_scale`, `ik_damping`.

Tests:
- `test_so101_mujoco_driver.py`: start, move to a joint target and measure the error, read back;
- the controller on the MuJoCo driver: reach a pose, reject an unreachable pose;
- one camera frame rendered headless.

## Phase 4: demonstration integration

- **Participants** (`demonstration/demonstration_participant.py`): `SO101Participant(name, spec, exp, kind)` with `kind` in `hardware`, `simulated` and `mujoco`. It is the `WXAIParticipant` with the SO-101 classes. The factory entries are `so101_hardware`, `so101_simulated` and `so101_mujoco`; the existing `mujoco_cameras` entry is reused.
- **Machine bindings** in `current_sysdep.template.yaml`: `so101_robot`, `simulated_so101` and `mujoco_so101`, all `available: false` in the template.
- **Collector recipes**: `xbox_simulated_so101_cameras.yaml`, `xbox_mujoco_so101_mujoco_cameras.yaml`, `xbox_so101_cameras.yaml`, `automove_*_so101_*.yaml`, and `so101_leader_so101_cameras.yaml` (Phase 5). There is also an AutoMove random-pose run with an SO-101 workspace.
- **Demonstration packs** record `joint-position` (L1) in LeRobot units. The pack yaml names `robot_exp: robot_so101`, so `list_available_packs` and the transfer flows find the robot.

## Phase 5: leader–follower teleoperation

`SO101LeaderParticipant` reads a leader arm through `lerobot.teleoperators` (`so101_leader`, torque off) and sends its joints to the follower participant at each tick. This is how most LeRobot datasets are recorded. The leader is calibrated with `lerobot-calibrate --teleop.type=so101_leader`. Without lerobot (see Phase 0), it reads the same Feetech bus.

## Phase 6: importing LeRobot datasets

`src/demonstration/import_lerobot_dataset.py`, the analogue of `import_robi_packs.py`, turns a LeRobot dataset (Hub id or local path, format v2/v3: parquet with `observation.state` and `action`, and MP4 videos per camera) into a BerryPicker demonstration pack:
- one demonstration per episode, the first N episodes or a sample;
- frames resampled to 10 fps and resized to 256×256;
- `observation.state` written as `joint-position` with the six joint names;
- the pack yaml with `robot_exp: robot_so101` and the cameras.

Reading the format needs only `pandas`/`pyarrow` and `cv2` (or `av`), not lerobot itself.

The pick of datasets is a separate decision. It should favor recordings with a fixed third-person camera that sees the whole arm, which is what visual proprioception needs; many LeRobot datasets have a wrist camera only.

## Phase 7: install and documentation

- `src/install/INSTALL-SO101.md`: the venv install (the result of Phase 0), the cloning of SO-ARM100, motor setup and calibration, serial port permissions on Linux.
- A line in BerryPicker's `CLAUDE.md` under "Where the design lives"; the status at the top of this document is kept up to date.
- `src/robot/so101/Verify_SO101.ipynb`: connect, read, move through a few joint targets, and the same in MuJoCo side by side, with rendered and real frames.

## Later, not in this plan

- Isaac Lab / LeIsaac scenes for training at scale on a Linux GPU machine.
- The bimanual SO-101 (`bi_so_follower`).
- LeKiwi, the mobile base with an SO-101 arm.

## Order and dependencies

| Phase | Needs | Can start without the arm? |
|---|---|---|
| 0 | the install check (and the arm for items 3–5) | items 1–2 yes |
| 1 | the MJCF | yes |
| 3 | Phase 1; the runtime refactor | yes |
| 6 | nothing | yes |
| 2 | Phase 0, the arm | no |
| 4 | Phases 1–3 | yes, with the simulated and MuJoCo kinds |
| 5 | Phase 2, the leader arm | no |
| 7 | all | — |

Phases 1, 3 and 6 can be done on the Mac now. Phase 6 gives new robot data for the ProprioTransfer paper without any hardware.

## Verification

- All new tests pass, and the existing WidowX, WidowX AI and AL5D tests still pass after the runtime refactor.
- On MuJoCo: an AutoMove recording of 10 demonstrations, imported as a pack, appears in the contact sheet and the ranges notebook of the ProprioTransfer experimental directory, with its joint ranges.
- On the arm: the joints read by `PositionController` match the MuJoCo model in the same pose within a few degrees. A recording with the leader arm plays back on the follower.

## Open questions

1. Do we have an SO-101 follower and a leader, and on which machine will they run?
2. Is installing `lerobot` into the BerryPicker venv acceptable, or should the Feetech bus code be copied (Phase 0)?
3. Should the LeRobot dataset importer (Phase 6) come first, for the ProprioTransfer paper?

## Sources

- LeRobot SO-101 documentation: https://huggingface.co/docs/lerobot/en/so101
- LeRobot `so_follower` source: https://github.com/huggingface/lerobot/tree/main/src/lerobot/robots/so_follower
- TheRobotStudio SO-ARM100, SO-101 simulation files: https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101
- LeIsaac in LeRobot EnvHub: https://huggingface.co/docs/lerobot/envhub_leisaac
- Isaac Lab SO-101 sim-to-real example: https://docs.nvidia.com/isaaclab/resources/sim-2-real-deployment-of-policies-trained-in-isaac-lab/so-101-keyboard-typing-with-isaac-lab
- isaac_so_arm101: https://github.com/MuammerBay/isaac_so_arm101
- RoboVerse SO-ARM100 MJCF: https://huggingface.co/datasets/RoboVerseOrg/roboverse_data/blob/main/robots/Siasun_SO-ARM100/mjcf/README.md
- SO-101 ROS 2 workspace: https://j3soon.github.io/ros2-essentials/so101-ws
