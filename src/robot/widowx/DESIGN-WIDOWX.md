# DESIGN: the WidowX 250s robot

**Status (2026-12-23):** everything in this document is implemented. What is planned, and the checks that are still open, are in `PLAN-WIDOWX.md`. The start and the soft stop are tested on the real robot (2026-11-27); the automove, the gamepad and the safe area only in Gazebo.

**How to stop the robot**: through the ready pose to the rest joints, then a soft torque off; see the decision at the end of §10.6.

This document describes the driver of the Interbotix **WidowX 250s** (`robot/widowx`, ROS 2 Humble, Interbotix SDK, Gazebo Classic) as it is implemented. The installation is in `INSTALL-WIDOWX.md`. The WidowX AI (`robot/wxai`, Trossen, MuJoCo) is a different robot with its own driver.

## 1. Components

| File | Role |
|---|---|
| `position.py` | `WidowXPose` (x, y, z in meters, roll, pitch, yaw in radians, checked against `POSE_MIN`/`POSE_MAX` of the exp/run) and `WidowXCommand` (a pose and a gripper action `hold`/`grasp`/`release` with an optional pressure). |
| `move.py` | Pure helpers for pose targets: `move_pose_by`, `move_pose_by_clamped`, `move_pose_towards` (velocity-limited step towards a target). |
| `joint_position.py` | `WidowXJointPosition`: the measured joints as the target of the proprioception training, with the joints and limits of `robot_widowx_joints/wx250s_4dof`. |
| `runtime.py` | `WidowXRuntime`: one Interbotix ROS node and executor shared by all WidowX arms of the process; `robot_startup` when the first controller starts, `robot_shutdown` when the last one stops. |
| `position_controller.py` | `PositionController`: the task-space controller. Wraps `InterbotixManipulatorXS`; the IK and the motion are done by Interbotix. |
| `simulated_position_controller.py` | `SimulatedPositionController`: the same interface without ROS. No kinematics: every pose within the limits is reachable, and a move sets the pose. |
| `simulation/run_gazebo.py` | Launches Gazebo with the WidowX (named `widowx_gazebo`, so that it does not use the names of the real robot, `wx250s`) and a fixed camera (`fixed_camera.sdf`), the Interbotix SDK simulator (`xs_sdk_sim`, robot name `wx250s_sdk`), and the bridge. |
| `simulation/interbotix_gazebo_bridge.py` | Mirrors the joint states of the SDK simulator into the Gazebo trajectory controllers. |

The demonstration participants are created in `demonstration/demonstration_participant.py` from the bindings of `machine/current` (factories `widowx_hardware` for the real robot and Gazebo, `widowx_simulated` for the headless simulation, `widowx_automove_leader` for the automove).

What `WidowXParticipant` records at every step (since 2026-12-26):
- **action**: where the arm is. `joint-position`, the measured joints by name and the gripper (finger position, m), and `widowx-position`, the measured pose of the gripper (forward kinematics of the measured joints: it includes the sag at the motors, not the bending of the links).
- **annotation**: the state of the robot, and in `command` the last executed command (pose, gripper action and pressure).

Older demonstrations have the command as the action, `widowx-command`, and the measured state only in the annotation.

## 2. Configuration

The exp/runs are in `data/expruns/robot_widowx/`:

- `position_controller_wx250s_00`: the real robot (`interbotix_robot_name: wx250s`, the `xs_sdk` driver).
- `position_controller_gazebo_wx250s_00`: Gazebo (`interbotix_robot_name: wx250s_sdk`, the SDK simulator).

Both stream commands at 10 Hz: `moving_time: 0.1`, `accel_time: 0.05`. `startup_pose: ready` and `shutdown_pose: sleep` start from and return to the parked arm (§6, §10). The task-space limits `POSE_MIN`/`POSE_MAX` are only a coarse box; whether a pose can actually be reached is decided by the IK (§4).

## 3. Motion

`PositionController.move(command)` calls `bot.arm.set_ee_pose_components(...)` with the current measured joints as the IK seed. Interbotix solves the IK numerically (`modern_robotics.IKinSpace`), checks the solution (§4), publishes it with the trajectory time `moving_time`, and then the gripper action is applied. A rejected pose raises `ValueError`.

The streaming controllers (the automove `remote_control/widowx_automove_controller.py`, the gamepad `remote_control/widowx_xbox_end_effector_controller.py`) send on every tick a small step towards their target, computed with the configured velocities and `move_pose_towards` / `move_pose_by_clamped`. With `moving_time: 0.1` each step is a 0.1 s trajectory.

### 3.1 Gain of the motors

`start_robot` writes `Position_P_Gain` = `position_p_gain` (1500; factory value 800) to the motors in `position_p_gain_motors`: waist, shoulder, elbow, and the shadow motors of the last two. The controller in the motors is proportional only, so the arm needs a position error to carry its weight, and sags; a higher gain needs a smaller error. The reasons for the value are in `PositionController._set_position_gain`, the measurements on the real arm in `PLAN-WIDOWX.md` §6. It is written motor by motor, since a group write does not reach the shadow motors, and at every start, since the motors lose it when they lose power. The simulator accepts the write and ignores it.

### 3.2 Temperature of the motors

A motor that reaches its own temperature limit (read on glassy: 80 C, and 72 C for wrist_rotate and gripper) switches its torque off, and the arm falls. `PositionController` therefore reads `Present_Temperature` of the motors in `temperature_motors`, prints them, and raises if one is too hot:

- **Start**, before the torque on: hotter than `temperature_max_start` (50 C). The arm stays parked.
- **Stop**, after the arm is parked and the torque is off: hotter than `temperature_max_stop` (60 C). The printed text has the change since the start. The recorder still saves the metadata of the demonstration; its images are not converted to video.

The limits are first estimates; the motors were at 28-36 C after the motion tests. Nothing is checked during the movement, so one very long demonstration is not protected. After the error the driver is left running, as after every exception. The simulation has no temperatures: its `temperature_motors` is empty.

## 4. Reachability

`PositionController.can_reach(pose)` asks whether the arm can go to a pose. It calls `set_ee_pose_components(..., custom_guess=<current joints>, execute=False)` and returns its success flag. It is used in two ways:

- **Waypoint sampling**: the automove samples random poses in its workspace and keeps the reachable ones (`generate_waypoints`), before any motion.
- **Per-tick step check**: the automove checks every intermediate step (`next_command`), the gamepad controller every candidate step (§4.2).

The automove is shared with the WidowX AI (`robot/wxai`), whose `can_reach` is a pure IK check on the MuJoCo model, with no speed condition.

### 4.1 Interbotix's checks

`InterbotixArmXSInterface._check_joint_limits` accepts an IK solution only if

1. every joint is within its position limits, **and**
2. every joint can get there from the last commanded joints (`joint_commands`) within `self.moving_time` without exceeding its velocity limit: `|goal - current| / moving_time <= joint_velocity_limit`.

Condition 2 belongs to a motion that is about to be executed. For `can_reach` with `execute=False` it turns the question "can the arm be at this pose" into "can the arm get there within one `moving_time`". `can_reach` therefore leaves it out (§5), unless it is called with `check_speed=True`: then the pose must be reachable in the next step, with a 10 % margin (`0.9 * moving_time`), because `move` solves the IK again from newer measured joints.

### 4.2 Infeasible steps of the gamepad

The gamepad controller calls `can_reach(candidate, check_speed=True)`. Without the speed check a step could pass `can_reach` and then raise in `move`, which ended the collection; this happened near full stretch, where 1 cm needs a large elbow movement, and when the roll passed ±180° (2026-12-23, Gazebo).

- When the full step is refused, it tries a half and a quarter step. Near full stretch only these are slow enough; without them the arm could not move back.
- When all are refused, the step is skipped: the target stays, the gamepad rumbles on every refused tick, and the terminal shows `NOT REACHABLE: ...` once, then `OK` when a step is accepted again (the signals are configurable, §11). `last_target_rejected` and `rejected_target_count` are in the telemetry.
- The home button asks for the whole way in one step, so it works only close to the starting pose.
- The edge of `POSE_MIN`/`POSE_MAX` clamps the target without a signal; the safe area (§11) is normally smaller and does signal.

Tested in Gazebo with a scripted gamepad: full stretch and back, roll past ±180°, a large yaw, and the home button from far away, with no stop of the collection.

## 5. Waypoint sampling with the streaming `moving_time`

**Observed** (2026-11-27, glassy/lboloni, Gazebo, `automove_gazebo_widowx_gazebo_cameras`): the automove rejected all 10000 sampled waypoints, `RuntimeError: Could not sample 10 reachable WidowX waypoints in 10000 attempts`. The arm was in the sleep pose `[0, -1.8, 1.55, 0, 0.8, 0]`. The log shows IK solutions that are valid joint configurations, for instance `[-0.06, -0.31, 1.06, -0.07, -0.93, 0.05]` for x=0.31, z=0.22, pitch=-0.18, still marked unreachable.

**Cause**: condition 2 of §4.1 with `moving_time: 0.1`. From the sleep pose, any waypoint of the workspace is more than 0.1 s of motion away at the joint velocity limits, so every sample fails. The real robot starts from the sleep pose too and would fail in the same way. The headless simulation did not show it, because `SimulatedPositionController.can_reach` has no kinematics.

### 5.1 Fix

`can_reach` checks only the joint position limits (condition 1). The speed is still checked by `move`, which runs the same Interbotix check with the real `moving_time` before publishing a step. This gives `can_reach` the same meaning as in the WidowX AI driver: the pose has an IK solution within the joint limits, found from the current joints.

During the check, `can_reach` sets the arm's `moving_time` to infinity, which makes every speed in condition 2 zero, and restores it afterwards. `moving_time` is a public attribute of `InterbotixArmXSInterface` (set by `set_trajectory_time`); setting it directly, unlike `set_trajectory_time`, does not write the motor profile registers, so the check stays free of side effects.

**Consequence for the per-tick checks**: a step that has an IK solution but would need a jump (for instance to another IK branch near a singularity) is accepted by `can_reach`, and then rejected by `move` with `ValueError`, which ends the collection. For the automove this is still so; the gamepad controller checks the speed as well (§4.2).

## 6. Start and stop through the ready pose

### 6.1 Problem

This section describes the behavior before the ready pose was introduced. The sleep pose (joints `[0, -1.8, 1.55, 0, 0.8, 0]`, gripper at x=0.12, z=0.08) is folded down on the rest, far outside the workspace of the demonstrations. Starting from it is a general problem, not only for the waypoint sampling of §5:

- the first streamed segment interpolates in task space from the sleep pose to the first target; the intermediate poses pass close to the base and may have no IK solution;
- every move from it is far more than one `moving_time` (0.1 s) of motion, so Interbotix rejects it (§4.1);
- the existing transitions have the same flaw: `go_sleep` / `go_home` call `go_to_sleep_pose` / `go_to_home_pose` with `moving_time=None`. Interbotix checks the speed with the arm's current `moving_time` (0.1 s after streaming) **before** it applies a given `moving_time`, so with the streaming configuration `shutdown_pose: sleep` is rejected from any pose in the workspace, and `startup_pose: home` from the sleep pose. The motion test of 2026-11-27 worked only because it called `set_trajectory_time(moving_time=3.0)` first.

Interbotix's home pose (all joints 0, gripper at x=0.46, z=0.36) is not a good place to start either: it is outside the workspace box of the random-movement runs (x <= 0.38, z <= 0.32), with the wrist in the singular configuration where `forearm_roll` and `wrist_rotate` are aligned.

### 6.2 Design

A **ready pose**, in the middle of the workspace, between the sleep pose and the demonstrations:

- **Ready pose = `POSE_DEFAULT`** (x=0.30, y=0, z=0.20, level gripper). This is already the pose where the headless `SimulatedPositionController` starts, so the simulated, the Gazebo and the real demonstrations all start from the same pose.
- **`READY_JOINTS` in the robot exp/run**: the joint configuration of the ready pose, `[0.0, -0.40, 1.09, 0.0, -0.70, 0.0]` (IK of `POSE_DEFAULT` with `modern_robotics` and `mr_descriptions.wx250s`, the same solution from the zero and from the sleep seed). Stored explicitly, not solved at runtime, so that the path is fixed and can be checked. The WidowX AI exp/runs have `SLEEP_JOINTS` in the same way.
- **Transitions are joint-space moves**, `set_joint_positions` with a long trajectory time (`transition_time`, 3 s), not task-space streams. A joint-space move has no IK and no intermediate pose to reach. Before the move, `set_trajectory_time(transition_time)`, so that the speed check of §4.1 uses it; afterwards back to the streaming `moving_time` and `accel_time`.
- **Stabilize**: after the blocking move, wait until every measured joint is within `settle_tolerance` (0.05 rad) of the goal; raise if it does not happen within `settle_timeout` (2 s).

**Start** (`startup_pose: ready`):

1. The arm must be in the sleep pose (measured joints within `sleep_tolerance`, 0.2 rad, of the sleep joints of Interbotix), otherwise raise with a message to park it. This keeps the joint-space path sleep → ready the one that has been checked. The tolerance is looser than `settle_tolerance`, because with the torque off the real arm rests on its cradle about 0.1 rad below the sleep joints (2026-11-27: shoulder -1.91 instead of -1.80, elbow 1.63 instead of 1.55).
2. Set the trajectory time to `transition_time` (`set_trajectory_time`, which writes the profile of the motors), then torque on for all motors (`robot_torque_enable("group", "all", True)`), then `capture_joint_positions()` (as Interbotix requires after the torque was off). When the torque comes on, the motors go to their last goal (the sleep joints commanded at the last stop) from where the arm rests on the cradle; with the transition time this takes 3 s instead of a 0.1 s jerk.
3. Transition to `READY_JOINTS`, stabilize.

**Stop** (`shutdown_pose: sleep`):

1. Transition to `READY_JOINTS`, stabilize. From the last pose of a demonstration (inside the workspace) this is a short move.
2. Transition to the joints where the arm rested at the start (§10.2), stabilize.
3. Soft torque off for all motors (§10.3): the arm rests on its cradle. The `xs_sdk` driver keeps running; the next start switches the torque on again (step 2 of Start).

The transitions happen in `WidowXParticipant.start` / `stop`, which the recorder calls before the first and after the last tick (`DemonstrationRecorder.run`), so they are not part of the recorded demonstration: every demonstration starts at the ready pose.

**Waypoint sampling before the start**: the automove samples its waypoints in `bind`, before `start_robot`, with the arm still in the sleep pose. Before the start, `can_reach` seeds the IK with `READY_JOINTS` instead of the measured joints, since the arm will move from there (the WidowX AI `can_reach` uses its `SLEEP_JOINTS` before the start in the same way). The fix of §5 is still needed: before the start Interbotix's `joint_commands` are the sleep joints, so the speed check would still reject every sample.

### 6.3 Implementation

In `position_controller.py`: `_transition` (the joint-space move and the wait until the joints settle), `_at_joints`, the `ready` branch of `start_robot`, and `go_sleep` / `go_home`, which use `_transition`. The options `hold` and `default` also exist; `default` streams to `POSE_DEFAULT` with `moving_time` and has the flaw of §6.1, it is superseded by `ready`.

Fields of both `robot_widowx` exp/runs (`position_controller_wx250s_00`, `position_controller_gazebo_wx250s_00`):

```yaml
# "ready": from the sleep pose, torque on, joint-space move to READY_JOINTS (= POSE_DEFAULT).
# "sleep": through READY_JOINTS to the sleep pose, then torque off.
startup_pose: ready
shutdown_pose: sleep
READY_JOINTS: [0.0, -0.40, 1.09, 0.0, -0.70, 0.0]
transition_time: 3.0
settle_tolerance: 0.05
settle_timeout: 2.0
sleep_tolerance: 0.2
```

`SimulatedPositionController` starts at `POSE_DEFAULT`, which is the ready pose, and ignores the new fields.

## 7. Tests of §5 and §6

- **Unit tests** (`test/robot/widowx/test_widowx_controller.py`, with the fakes of `widowx_test_support.py`): `can_reach` runs with an infinite `moving_time`, restored afterwards, seeded with `READY_JOINTS` before the start and the measured joints after it; the start from the sleep joints goes to `READY_JOINTS`, from another pose it raises; the stop goes through `READY_JOINTS` to the rest joints, then torque off; a transition that does not settle raises.
- **Gazebo** (2026-11-27, glassy/lboloni): full episode with `automove_gazebo_widowx_gazebo_cameras` (§9.4).
- **Real robot** (2026-11-27, glassy/lboloni): start and stop, two cycles, the second from the torqued-off arm on the cradle (§8).

## 8. Findings from the tests

- **IK seed for sampling**: with the `READY_JOINTS` seed the sampling converges much better than from the sleep joints, where many samples ended at joint values in the hundreds of radians. First Gazebo run (2026-11-27): 10 waypoints in 10 attempts.
- **Start and stop through the ready pose, first Gazebo run (2026-11-27, glassy/lboloni)**: confirmed by watching and by a joint-state log: sleep → `READY_JOINTS` in about 3 s, the waypoints, then back to `READY_JOINTS` and sleep.
- **Wrist singularity with a fixed yaw (fixed by option 1, see §9)**: the random-pose automove (`automove_widowx_random_pose_00`) fixes `yaw: 0` (and `roll: 0`), so the gripper always points along +x, whatever the waist heading. For `y != 0` the wrist must twist back against the waist: `forearm_roll` and `wrist_rotate` move in opposite directions (up to ±1.05 rad at a waist of 0.73 rad in the log). With a pitch near 0, `wrist_angle` is near 0 and these two axes are aligned: this is the singular configuration, in which the numerical IK can jump between solutions. On 2026-11-27, at tick 81, the per-tick `can_reach` accepted a step (after §5.1 it no longer checks the speed) whose solution moved `forearm_roll` from -0.74 to -0.11 and `wrist_rotate` from 0.73 to 0.11, about 6 rad/s; `move` rejected it (`Interbotix could not reach WidowX target`, x=0.29, y=0.00, z=0.28, pitch=0.11) and the collection ended. Before §5.1 the same step would have been rejected by `can_reach`, and the automove would have raised `intermediate pose is unreachable` instead. Three fixes were considered; the first was chosen:
  1. **Yaw follows the heading** (implemented, §9): sample the yaw as `atan2(y, x)` (optionally plus a small random offset), so that the gripper points away from the base, as on the 5-DOF AL5D. `forearm_roll` and `wrist_rotate` then stay near 0 and the arm stays away from the singularity.
  2. **Keep the pitch away from 0**: for instance pitch in [-0.6, -0.2]. Avoids the alignment of the two axes but narrows the workspace, and the large wrist twist remains.
  3. **Fixed `forearm_roll`**: solve the IK with `forearm_roll` locked at 0, i.e. treat the arm as 5-DOF, so that the yaw cannot be chosen freely. Larger change, in the IK itself.
- **Automove on the real arm sank to the table (fixed 2026-12-26, glassy)**: the first run of `src/demonstration/widowx_motion_test.py` was to move 6 cm to the front at z 0.20; the gripper sank from z 0.184 to 0.021 in 8 s, rested on the table, and the waypoint was never reached. `next_command` computed each step from the measured pose. The real arm sags under its weight (1-2 cm at the ready pose), so every step started from the sagged pose, and the sag added up. Gazebo does not show this, because `xs_sdk_sim` has no sag. Now the steps start from the last commanded pose (`get_target`), and a waypoint is reached when the command is there. Second run on the real arm: z stayed within 0.184-0.190, a constant sag of 1-2 cm below the commanded 0.20 (the motors have no integral gain).
- **Ctrl-C did not park the arm (fixed 2026-12-26, glassy)**: `rclpy` installs its own handler for Ctrl-C, which shuts ROS down at once, so the stop could not reach the driver and the arm stayed where it was, with the torque on. `WidowXRuntime.create_manipulator` puts back the handler of Python (`KeyboardInterrupt`), and the recorder parks the arm. Tested in Gazebo.
- **Quick first step (fixed 2026-12-26, glassy)**: the first image of the USB cameras took 0.6 s in the first tick, and the automove made up for it in one step (2.5 cm at 4 cm/s). `FixedCameraParticipant.start` now reads the first image; the first tick takes 48 ms.
- **Gazebo camera rate (fixed 2026-12-23, glassy)**: the camera publishes at 10 Hz, but the recorder saw about 8 Hz or less, with long gaps, and stopped with `Stale ROS camera frames`. The frames were lost in the delivery: `RosImageCameraController` subscribed with the best effort QoS. Measured over 20 s on the same topic: best effort 61 frames, largest gap 4.8 s; reliable 200 frames, largest gap 0.11 s. It now subscribes with reliable QoS (the publisher must be reliable too). `max_frame_age` is 2.0 s: a late frame is repeated in the recording, with its age in the telemetry, and only a silent camera stops the collection. An `automove_gazebo_widowx_gazebo_cameras` episode then had no repeated frame in 135 steps (largest age 0.09 s). The `max_frame_age: 0.5` override of glassy was removed.
- **Torque on at the start**: the Dynamixel motors keep their last goal position (the sleep joints) while the torque is off, but the real arm sags onto its cradle, about 0.1 rad below them. Switching the torque on therefore moves the arm back up to the last goal, with the profile set at that moment; hence the transition time is set before (§6.2, Start, step 2). Confirmed on the real robot (2026-11-27, glassy/lboloni): two start/stop cycles, the second from the torqued-off arm on the cradle (shoulder -1.91). Each start took 3.5 s to `READY_JOINTS` (measured within 0.03 rad; the gripper at x=0.295, z=0.190, about 1 cm below `POSE_DEFAULT` from gravity), each stop 6.9 s. In a joint log at 10 Hz every move was smooth, at most 0.72 rad/s, with no jerk when the torque came on.
- **Trajectory time logged**: the Interbotix motion test of 2026-11-27 called `set_trajectory_time(moving_time=3.0)`, while the startup log showed the default 2.0 s; the log is written at construction, before the call. Not an issue, noted to avoid confusion.

## 9. Yaw that follows the heading (fix of the wrist singularity, §8)

### 9.1 Design

A new kind of pose field for the random-pose automove (`remote_control/widowx_automove_controller.py`), allowed only for `yaw`:

```yaml
pose:
  yaw: {heading: [0.0, 0.0]}
```

The yaw is the heading of the gripper position seen from the base, plus an offset: `yaw = atan2(y, x) + offset`, with the offset drawn uniformly from the range, wrapped to [-π, π]. With offset 0 the gripper points straight away from the base, as on the 5-DOF AL5D, so `forearm_roll` and `wrist_rotate` stay near 0 and the arm stays away from the singularity where they are aligned. The offset range is kept in the configuration, but for the WidowX 250s it must be 0 (§9.3).

**Sampling** (`_sample_pose`): the fields are sampled in the order of `WidowXPose.FIELDS`, so `x` and `y` are known when `yaw` is computed.

**Approach** (`next_command`): the fields of the step are moved independently towards the waypoint (`move_pose_towards`), each with its own velocity. Interpolating the yaw in the same way would let it arrive earlier or later than the position, and the gripper would turn away from the heading in between, which brings back the wrist twist. With `heading`, the yaw of every step is therefore recomputed from the position of the step: the offset (current yaw minus the current heading) is moved towards the offset of the waypoint with the yaw velocity (`move_towards`, angular), and the yaw of the step is the heading of the step plus that offset. The yaw then changes by the heading change of the step (at most the xy velocity over the distance from the base, 0.08 / 0.22 ≈ 0.4 rad/s in the workspace of the random-movement runs) plus the offset change (at most the yaw velocity).

**Limits check** (`_read_pose_fields`): the minimum and maximum poses checked against `POSE_MIN`/`POSE_MAX` use the offset range for the yaw, since the heading depends on the sampled position; the yaw of every sampled pose is checked anyway when the pose is created.

**Exp/run**: `automove_widowx_random_pose_00` uses `yaw: {heading: [0.0, 0.0]}`, before `yaw: {fixed: 0.0}`. With a fixed yaw it runs into the singularity on any machine with the real IK (Gazebo or the real robot). The headless simulation is not affected, apart from the different yaw values.

### 9.2 Implementation and tests

1. `widowx_automove_controller.py`: `heading` in `_read_pose_fields` (only for `yaw`), in `_sample_pose`, and the yaw recomputation in `next_command`.
2. `data/expruns/automove/automove_widowx_random_pose_00.yaml`: `yaw: {heading: [0.0, 0.0]}` (first `[-0.2, 0.2]`, see §9.3).
3. Tests (`test/remote_control/test_widowx_automove_controller.py`): sampled waypoints have `yaw - atan2(y, x)` within the offset range; every step of an approach has `yaw - atan2(y, x)` moving monotonically from the start offset to the waypoint offset; `heading` for another field is rejected.
4. Gazebo (glassy/lboloni): a full episode with `automove_gazebo_widowx_gazebo_cameras`, seed 73017; in the joint log `forearm_roll` and `wrist_rotate` stay within about ±0.3 rad.

### 9.3 Why the offset must be 0

The first Gazebo run with `heading: [-0.2, 0.2]` (2026-11-27, glassy/lboloni) failed at tick 51 in the same way as with the fixed yaw: a step at x=0.27, y=-0.10, z=0.29, pitch=0.00, with a yaw offset of only -0.09 rad, needed `forearm_roll` to go from 1.33 to 0.42 and `wrist_rotate` from -1.31 to -0.42 in one tick.

The reason is the geometry of the wrist. Relative to the forearm, the gripper has to bend vertically (by the difference between the gripper pitch and the forearm pitch) and sideways (by the yaw offset from the heading). The wrist does this by turning `forearm_roll` to the direction of the bend, `atan2(sideways, vertical)`, bending by `wrist_angle`, and turning back with `wrist_rotate` to keep the roll 0. With a sideways bend that is not 0, whenever the vertical bend passes through 0 during a move (which happens for many pairs of waypoints with the random pitch), `forearm_roll` has to swing through ±π/2 within a short distance, and the numerical IK jumps. With the fixed yaw of §8 the sideways bend was the whole heading, so this happened even more often.

With offset 0 the bend is purely vertical, `forearm_roll` and `wrist_rotate` stay at 0, and passing through the straight wrist is harmless. So the WidowX 250s random movements keep the gripper pointing away from the base, like the 5-DOF AL5D. If a yaw offset is wanted later, the pitch range has to keep the vertical bend away from 0, or the IK has to handle the wrist flip (§8, option 3).

### 9.4 Result

Gazebo, 2026-11-27, glassy/lboloni, `automove_gazebo_widowx_gazebo_cameras`, seed 73017 (`data/demonstration/freeform/2026_11_27__16_07_17`): the full episode, 10 waypoints, 136 steps, 136 frames. The first recorded pose is the ready pose (x=0.30, y=0, z=0.20). `forearm_roll` stayed within [-0.02, 0.03] rad and `wrist_rotate` within [-0.03, 0.02]; the largest joint step per tick was 0.15 rad (`wrist_angle`). No tick overran (largest work 16 ms of the 0.1 s tick). The joint log showed sleep → ready → waypoints → ready → sleep. The largest camera frame age was 0.31 s, which passed only with a workaround on glassy, no longer needed (§8).

## 10. A soft stop: no drop when the torque goes off

### 10.1 Problem

At the end of a stop (§6.2) the arm holds the nominal sleep joints of Interbotix (shoulder -1.80, elbow 1.55), and then the torque goes off. The real arm rests on its cradle about 0.1 rad lower (shoulder -1.91, elbow 1.63), so it drops onto the cradle, with an audible knock (2026-11-27, glassy/lboloni). Two remedies, both implemented, each can be switched on or off:

### 10.2 A: park where the arm rests

`start_robot` with `startup_pose: ready` records the measured joints of the parked arm (`rest_joints`) before it switches the torque on: this is where the arm rests on its cradle. `go_sleep` goes through `READY_JOINTS` to `rest_joints` instead of the nominal sleep joints; before such a start (other startup poses) it uses the nominal sleep joints. The arm is then on the cradle when the torque goes off, and has nothing to fall. A start from up to `sleep_tolerance` away from the nominal sleep joints returns there at the stop, which is also a place where the arm was resting.

**Joint limits**: the cradle is beyond the joint limits of Interbotix: the shoulder rests at -1.911 (lower limit -1.885), the elbow at 1.649 (upper limit 1.606). Interbotix rejects goals outside the limits (the first real-robot try of A failed with `Interbotix rejected the WidowX transition`, and left the arm at the ready pose), so the rest joints are clamped into `group_info.joint_lower_limits` / `joint_upper_limits`. The arm then stops about 0.03-0.04 rad above the cradle instead of 0.11 rad.

Remaining risk: the clamping, and the motors stopping within `settle_tolerance` of the goal, leave a small drop; B removes it.

### 10.3 B: lower the motor output before the torque goes off

The Dynamixel X-series register `Goal_PWM` (0-885) limits the output voltage of the motor in every operating mode, also in the position mode used by Interbotix, and can be written with the torque on. After the arm has reached its rest joints, the stop sets `Goal_PWM` to `pwm_ramp_start` and lowers it linearly to 0 over `torque_off_ramp_time` (2 s, 20 steps), so that the arm settles onto the cradle under gravity, and only then switches the torque off. `pwm_ramp_start` is 90, about 10 % of `pwm_max`: holding the arm needs only a few percent (§10.6), so a ramp from `pwm_max` would spend nearly all its time where nothing happens (refinement of 2026-11-27; the first version ramped from `pwm_max`). With the torque off, `Goal_PWM` is set back to `pwm_max`, and it is set to `pwm_max` again at the start before the torque comes on, so that an interrupted stop does not leave a weak arm. `torque_off_ramp_time: 0` switches B off.

The writes go through `bot.core.robot_set_motor_registers("single", name, "Goal_PWM", value)`, one motor at a time: a group write (`"group", "arm"`) reaches only the joints of the group, not the shadow motors (`InterbotixDriverXS::set_motor_registers`). The motors are listed in the exp/run as `pwm_ramp_motors`: the motors that carry the arm, `shoulder`, `shoulder_shadow`, `elbow`, `elbow_shadow`, `wrist_angle` (the first version had all six arm joints and the two shadows; fewer motors make every step of the ramp shorter). The gripper is not in the list: it runs in PWM mode, where `Goal_PWM` is its command.

Not used: `Goal_Current` limits the current only in the current-based position mode, and switching the operating mode needs the torque off, which is the drop to avoid.

On the real robot the arm sinks during the ramp, so `Goal_PWM` does limit the output in position mode (§10.6).

### 10.4 Configuration

```yaml
# soft stop (section 10): the stop parks at the joints where the arm rested at the
# start; then lowers Goal_PWM over torque_off_ramp_time (0: off) before torque off
torque_off_ramp_time: 2.0
pwm_max: 885
pwm_ramp_start: 90
pwm_ramp_motors: [shoulder, shoulder_shadow, elbow, elbow_shadow, wrist_angle]
```

A has no switch: it applies whenever the start was `ready`.

### 10.5 Implementation and tests

1. `position_controller.py`: `rest_joints` in `start_robot`; `go_sleep` to `rest_joints`; `_set_pwm(value)` over `pwm_ramp_motors`; the ramp and the restore in `stop_robot`; the restore before the torque on in `start_robot`.
2. Both `robot_widowx` exp/runs: the fields of §10.4.
3. Tests: the fakes record the register writes; the stop goes to the rest joints, writes a decreasing `Goal_PWM` ending at 0 before the torque off, and `pwm_max` after; the start writes `pwm_max` before the torque on; with `torque_off_ramp_time: 0` no register is written at the stop.
4. Real robot, glassy/lboloni: one start/stop cycle with A only (`torque_off_ramp_time: 0`), one with A and B, listening for the knock and logging the joints at 10 Hz (the drop at the torque off is visible as a step in shoulder and elbow).

### 10.6 Result on the real robot (2026-11-27, glassy/lboloni)

Two cycles from the torqued-off arm on the cradle (shoulder -1.911, elbow 1.649), joints logged at 10 Hz:

- **A only** (`torque_off_ramp_time: 0`, two runs): the stop went to the clamped rest joints (-1.885, 1.606); the arm settled at -1.893 / 1.612, the torque went off, and within one sample (0.2-0.3 s) it was on the cradle at -1.911 / 1.649: a drop of about 0.02 / 0.04 rad instead of 0.11 / 0.08 without A. Stop 8.4 s. (The first reading of the first run took this drop for a move with the torque on; the second run, logged around the stop, showed the order.)
- **A and B** (`torque_off_ramp_time: 2.0`): the arm held at -1.893 / 1.614 during the whole ramp, then fell to -1.910 / 1.649 within one sample (0.3 s) at its end: the same drop as with A only, no gradual sinking. Stop 18.9 s: the ramp takes about 9 s instead of 2, since every one of the 168 `Goal_PWM` writes is a separate service call (about 50 ms each).

The remaining drop comes from the clamping: the cradle is 0.026 rad below the shoulder limit and 0.043 rad above the elbow limit. These limits are also the position limits in the EEPROM of the motors (`wx250s.yaml`), so the motors cannot be commanded onto the cradle.

Open after these runs, answered below: whether `Goal_PWM` limits the output in position mode at all (read it back during a ramp with `robot_get_motor_registers`), or only the last steps matter (holding the arm against gravity may need only a few percent of the PWM, so a linear ramp from 885 releases it in its last step). If B is kept: ramp only the motors that carry the arm (shoulder, shoulder_shadow, elbow, elbow_shadow, wrist_angle), and spend the ramp in the low range (for instance from 20 % to 0).

**First decision (2026-11-27)**: A and B together, B still ramping from `pwm_max`. Listening at the robot: with A only there was still a knock; with A and B the stop was quiet ("nice"). In the joint log of that run the shoulder began to sink in the last step before 0 (5 % of `pwm_max`) and reached the cradle over 0.2 s instead of at once: `Goal_PWM` does limit the output in position mode, but holding the arm needs only a few percent of it. Possible refinement, not needed now: start the ramp at about 10 % and ramp only the motors that carry the arm, which would spread the sinking over the ramp and shorten the stop (now 18.9 s).

**Refinement tried (2026-11-27, glassy/lboloni)**: `pwm_ramp_start: 90`, 5 motors. The ramp took about 5.5 s (the 5 writes per step take longer than the 0.1 s step), the stop 16.1 s instead of 18.9 s. The arm held at -1.893 / 1.614 until the last quarter of the ramp, then sank over 0.3 s to -1.908 / 1.646, and the torque off moved it only the last 0.003 rad onto the cradle (before the refinement: 0.017 / 0.035 rad at once). The sinking starts at about 20 of 885 (2 %); `pwm_ramp_start` could go down to about 45 to spread it over the whole ramp.

**Decision (2026-11-27): this is the way to stop the WidowX 250s.** Confirmed by listening at the robot in two runs ("fine"). Every stop of a `robot_widowx` controller with `shutdown_pose: sleep`:

1. joint-space move to `READY_JOINTS`, settle (§6);
2. joint-space move to the rest joints recorded at the start, clamped into the joint limits, settle (A, §10.2);
3. `Goal_PWM` of `shoulder`, `shoulder_shadow`, `elbow`, `elbow_shadow`, `wrist_angle` from 90 down to 0 in 20 steps over `torque_off_ramp_time: 2.0` (B, §10.3); the arm sinks onto the cradle over about 0.3 s near the end;
4. torque off for all motors; `Goal_PWM` back to `pwm_max`.

Keep these settings (`torque_off_ramp_time: 2.0`, `pwm_ramp_start: 90`, the five `pwm_ramp_motors`) in both `robot_widowx` exp/runs, and do not stop the real robot by switching off the torque, killing `xs_sdk`, or with Interbotix's `go_to_sleep_pose` (the arm drops onto the cradle with a knock). Lowering `pwm_ramp_start` to about 45 would spread the sinking further, but is not needed.

## 11. Safe area: a wrapper around the robot controller, with feedback

### 11.1 Goal

Whatever controls the robot, the end effector stays inside a safe area. A command that leaves it is not executed, and the person at the robot gets a configurable signal. The safe area describes the surroundings of the robot (table, cameras). It is independent of the workspace of an automove, which describes a task and is limited by the safe area. `POSE_MIN` / `POSE_MAX` are only the representable range, also used to normalize poses.

### 11.2 Three parts

```
control tool -> SafeAreaController -> PositionController -> Interbotix
     |                 |
     +--> Feedback <---+      (rumble, beep, print)
```

| Part | Code | Configured in |
|---|---|---|
| Safe area: is this pose allowed? | `SafeBox` in `robot/safe_area.py`; another shape is another class with `violation(pose)` | `safe_area` of the robot exp/run, in the machine settings |
| Wrapper: what happens to a command? | `SafeAreaController` in `robot/safe_area.py` | - |
| Feedback: how is the person told? | `Feedback` in `remote_control/feedback.py` | `feedback` of the exp/run of the control tool |

- `can_reach` is a question: False outside, no signal, the cause in `reject_reason`.
- `move` is a command: outside, the robot keeps its last safe position, the gripper action is still executed, and the feedback signals. `WidowXParticipant` records the executed pose as the command, not the refused one.
- `move` also checks the measured position: if it is outside by more than `measured_margin`, it raises, which ends the collection and parks the arm. The commands can be right while the arm is not where it was sent (§8, the automove that sank).
- `move_joint_positions` and `move_cartesian` raise, since they are not checked.
- The start and the stop run inside the wrapped controller and are not checked: the sleep pose is outside the area. The default pose must be inside, checked when the wrapper is created.
- `rumble` repeats on every refused tick; `beep` (the terminal bell) and `print` come once, and `print` shows `OK` when the commands are accepted again.

`WidowXParticipant` creates the wrapper when `safe_area` is set, and prints a warning when it is null. The gamepad participant attaches the feedback.

### 11.3 How the tools use it

- **Gamepad**: asks `can_reach` first, with the full, half and quarter steps, so its target never leaves the area; the edge and an unreachable pose give the same rumble with a different text.
- **Automove**: `can_reach` is False outside, so it samples only waypoints inside; without a common part it stops with its "could not sample" error.
- **Any other tool** is protected by `move`, without code of its own.

### 11.4 Configuration

```yaml
# robot exp/run, in the _sysdep file of the machine; m, frame of the robot base
safe_area:
  type: box
  x: [0.20, 0.40]
  y: [-0.17, 0.17]
  z: [0.10, 0.34]
  measured_margin: 0.04

# exp/run of the gamepad
feedback: [rumble, print]
```

### 11.5 Limits

- Only the position of the end effector is checked: not the fingertips of a tilted gripper, the elbow, the cameras, or the arm against itself.
- The real arm sags 1-3 cm below its command (measured with the factory gain, before §3.1), so it can be that much below the lower limit.
- A diagonal step at the edge is refused as a whole; the arm does not slide along the edge.
- Notebooks that create a `PositionController` themselves (`Verify_Robot_WidowX.ipynb`, `Run_BehaviorCloning.ipynb`) are not protected.

### 11.6 Tests

Unit tests in `test/robot/test_safe_area.py`. Gazebo (2026-12-23, glassy, the box of §11.4): a scripted gamepad pushed against each of the six sides and back, the measured end effector stayed within x 0.202..0.400, y ±0.168, z 0.101..0.339; an automove with a workspace much larger than the box (x 0.10..0.55, y ±0.40, z 0..0.50) completed 5 waypoints inside it. Not tested on the real robot.
