# PLAN: the WidowX 250s robot

What is still to be done for the Interbotix **WidowX 250s** (`robot/widowx`). The implemented system is described in `DESIGN-WIDOWX.md`; when an item here is implemented, its description moves there.

**Status (2026-12-26):** the safe area is implemented; on the real arm it has starting limits, not yet measured on the table.

| | Item | State |
|---|---|---|
| §1 | Limits of the safe area on the real table | starting values set, to be measured |
| §2 | Checks on the real robot | the gamepad should wait for §1 |
| §3 | Smaller items | ideas, not decided |
| §4 | Simulation: from Gazebo Classic to MuJoCo | planned, nothing implemented |
| §5 | Recording the measured position, and demopacks for proprioception | done; longer trainings are open |
| §6 | Less sag: a higher gain in the motors | implemented, sag halved on the real arm |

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

## 5. Recording the measured position, and demopacks for proprioception

Planned 2026-12-26. All steps are done.

### 5.1 The issue

- In the demonstrations before Step 1 the action is the command (`widowx-command`), and the position where the arm really is only in the annotations. In the 10 real random episodes the two are 16 mm apart on average, 35 mm at most (the arm sags and follows with a delay); in Gazebo 5 mm and 7 mm.
- The images of the front camera (Orbbec) are 0.37 s behind the joints, those of the side camera 0.05 s (README of `_2026_11_widowx_random_movement`).
- `robot/position_factory.py` did not know the WidowX, so proprioception training cannot read its demonstrations.
- `Create_Demopack.ipynb` does not write the `<pack>.yaml` that `import_demopack` copies.

### 5.2 What the driver gives

| | Function of `PositionController` | Source |
|---|---|---|
| Measured joints | `get_state()["joint_positions"]` | motor encoders |
| Measured pose of the gripper | `get_position()` | forward kinematics of the measured joints |
| Measured finger position | `get_state()["gripper_position"]` | motor encoder |
| Commanded pose | `get_target()` | the last command |

The measured pose includes the sag at the motors, but not the bending of the links or the play after the encoders. Only an external measurement would show those.

### 5.3 Step 1: the recording

Implemented 2026-12-26, `DESIGN-WIDOWX.md` §1. Not yet run on the real arm.

### 5.4 Step 2: the cameras

Implemented 2026-12-26 in `camera/camera_modes.py` and `camera/camera_controller.py`; not yet used in a recording with the real arm.
- **Cause of the delay:** the Orbbec has no 10 images per second at 640x480 and sent 15; with a queue of 4 the recorder always got the oldest. Its 640x480 is also squeezed from 16:9.
- **Square images,** cut from the middle, never squeezed. Every view of `fixed_cameras_sysdep.yaml` has a `mode` (format, size, rate); `Verify_Cameras.ipynb` measures the modes and shows the best one. A camera that does not do what its mode says, or gives no image, is an error.
- **30 images per second and a queue of 1:** the images are about 0.1 s old when read, 0.1 s apart, and reading does not wait. At 10 per second every read waited for the next image, 0.2 s.
- **Capture time** of every image in the annotation, `cameras: capture_time`, on the clock of the `timestamp` of the robot, to pair the image with the position of the arm.
- Not corrected: the lens distortion. It would need a calibration with a checkerboard.

### 5.5 Step 3: the robot for the training (done 2026-12-26)

- `WidowXJointPosition(JointPosition)` in `src/robot/widowx`, one line in `position_factory.py`.
- `robot_widowx_joints/wx250s_4dof`: `JOINTS` waist, shoulder, elbow, wrist_angle; the limits from the range of the 20 random episodes, rounded outward, the same for the real arm and for Gazebo. `forearm_roll` and `wrist_rotate` do not move in them (±0.015 rad), so they are left out.

### 5.6 Step 4: the episodes and the demopacks (done 2026-12-26)

The 20 episodes are recorded again, and packed as `widowx-random-real` and `widowx-random-gazebo` by `src/_experimental/_2026_11_widowx_random_movement/pack_widowx_random.py` (its README). The action of a step in the packs is the measured position at the time of its images. The packs name the robot of Step 3.

### 5.7 Checks

1. Unit tests; a motion test in Gazebo: the action equals the measured state, the command is in the annotation.
2. The motion test on the real arm: the same, and the age of the frames from the new timestamps.
3. The packs: the arm model drawn over the images at the recorded joints must match, in both cameras.
4. Import of both packs, and a short proprioception training on each. Done 2026-12-26 with `Flow_VisualProprioception_CrossRobot.ipynb` (packs `real` and `gazebo`, `robot_variant: full`, `demo_order: null`, `eval_group: vp_testing`; VGG19 128, 10 epochs for the encoder, 100 for the regressor), one run each. Mean RMSE on the two test demonstrations, in units of the joint range:

   | | side camera | front camera | always the mean of the training data |
   |---|---|---|---|
   | real | 0.031 | 0.061 | 0.192 |
   | Gazebo | 0.027 | 0.053 | 0.191 |

Order, if the episodes are recorded again: the motion test on the real arm, the new recording, then 5.5 and the packs, which pair images and positions by the capture times.

## 6. Less sag: a higher gain in the motors

### 6.1 The issue

The real arm stays 1-3 cm below the commanded pose, and does not correct it. The position controller is inside each motor, and it is proportional only (read from the motors on glassy: P 800, I 0, D 0 on the waist, shoulder and elbow, the factory values). At the goal the error is 0 and so is the torque, so the arm sinks until the error is large enough to carry its weight.

- Calculated for a joint with two motors (XM430-W350, 4.1 Nm stall torque at 12 V): 1.5 degrees per Nm. Measured in two of the random movement episodes: elbow 1.5, shoulder 1.05 degrees per Nm, with up to 1.8 Nm on the shoulder and 1.5 Nm on the elbow.
- It is not a lack of power: `Goal_PWM` is at its maximum (885). The driver adds no gravity compensation.
- Gazebo has no motor controller and no sag.

### 6.2 Step 1: P from 800 to 1500 (implemented)

On the waist, shoulder and elbow, including the shadow motors, at every start (`DESIGN-WIDOWX.md` §3.1). The error goes with 1/P, so about half of the sag remains. 1500 is the value in the demos of Interbotix. Trossen recommends raising the gain against the sag, but warns that far above the default the motors may overload, so do not raise it further without a measurement.

### 6.3 Check on the real arm (done 2026-12-26, glassy)

`src/demonstration/widowx_motion_test.py`, one run with each gain, joints logged at 100 Hz. Both runs passed.

| | P 800 | P 1500 |
|---|---|---|
| gripper below the commanded z of 0.200 m | 9-16 mm | 5-9 mm |
| elbow error, still at the ready pose | 1.66 degrees | 0.91 degrees |
| shoulder error, still after the movement | 0.83 degrees | 0.40 degrees |
| waist error, still at the ready pose (friction) | 1.51 degrees | 0.79 degrees |
| largest elbow current | 543 mA | 525 mA |

The errors are about half, as calculated (800/1500 = 0.53). No motor errors, temperatures up by at most 2 degrees in both runs, soft start and stop unchanged. While streaming, the shoulder and elbow follow the 10 Hz steps of the commands a little more sharply (8-12 Hz: up to 0.07 degrees rms instead of 0.03); no vibration at higher frequencies, and none while still. This was a short, slow movement (about ten seconds with the arm up) near the ready pose; the temperatures and the stretched arm are still to be watched in the random movement episodes.

### 6.4 Later options, if the rest of the sag matters

- **I gain**: removes the constant error, but can overshoot, and pushes harder and harder when the arm is blocked.
- **Correct the command for gravity**: compute the load of each joint from the arm model and add the expected error to the command. No change in the motors, but it needs the weights, including the cameras or anything held.
- **Nothing**: the recording has the measured position as the action (§5.3), so the sag does not falsify the data.
