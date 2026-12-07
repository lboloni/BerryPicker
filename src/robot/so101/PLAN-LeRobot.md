# Plan: LeRobot SO-101 in BerryPicker

**Status (2026-12-07):**
- **Part A (the dataset importer) is implemented,** and one dataset is imported. Its record is the `README.md` of `src/_experimental/_2026_12_07_lerobot_import/`.
- **Parts B–E are a plan.**

This plan turns `DESIGN-LeRobot-SO101.md` (same directory) into work. It records Lotzi's answers to the design's open questions (2026-12-07):

1. **We have an SO-101 follower and an SO-101 leader.**
2. **The machine is configured by exprun YAML files.** The serial ports, the container, the calibration ids and which robots a machine has all live in expruns. Nothing machine-specific is in the code.
3. **LeRobot runs in its own container, not in the BerryPicker venv.** LeRobot pins its own versions of torch and other libraries. BerryPicker talks to the container over a socket; no LeRobot package is installed in `~/Documents/Develop/VirtualEnvs/BerryPicker`, and no second venv is made.
4. **The participants and collector recipes are those of the rest of BerryPicker,** including random movement (AutoMove). Random movement gets a safety layer specific to the SO-101, which keeps the arm inside a safe envelope.
5. **The importer of LeRobot datasets from Hugging Face is a separate project,** in its own experimental directory. It converts a dataset into a BerryPicker demonstration pack. One dataset of about the size of the other robots' packs is imported and added to the contact sheet and the ranges notebook of the ProprioTransfer paper.

Parts, in order of work:

| Part | What | Needs the arm? | Status |
|---|---|---|---|
| A | LeRobot dataset importer, one pack imported, added to the comparisons | no | done |
| B | The LeRobot container and the bridge to BerryPicker | for the last step | plan |
| C | The SO-101 robot package: positions, kinematics, strict simulator, MuJoCo, real controller | for the real controller | plan |
| D | Safety layer and random movement (AutoMove) | for the last step | plan |
| E | Demonstration participants, machine configuration, collector recipes, leader arm | for the hardware recipes | plan |

---

## Part A: the LeRobot dataset importer (separate project)

**Where:** `src/_experimental/_2026_12_07_lerobot_import/`. It does not import BerryPicker, and it does not need LeRobot. It reads the LeRobot format directly:
- `meta/info.json`;
- `meta/episodes/*.parquet`, the episode boundaries and the video time ranges;
- `data/*.parquet`, the joint values;
- `videos/<camera>/*.mp4`, AV1 or H.264.

Its dependencies are `huggingface_hub`, `pyarrow` and `av` (PyAV, which decodes AV1). They are installed in the BerryPicker venv; they do not conflict with torch.

**Files:**
- `lerobot_dataset.py`: download a dataset (or only some episodes) with `huggingface_hub.snapshot_download`; read the metadata, the episode table, the joint values of each frame, and the frames of an episode from the concatenated videos.
- `to_demopack.py`: convert the episodes into a BerryPicker pack with the layout of the imported packs (`g1-left-arm-freeform` and the others):
  - one directory per demonstration, holding `_action.yaml`, `_annotation.yaml`, `_metadata.yaml` and one jpg per frame and camera (`{i:05d}_{camera}.jpg`);
  - the pack yaml `<pack>/<pack>.yaml`;
  - a `dataset_info.yaml` with the ranges of the joints.
- `Import_LeRobotDataset.ipynb`: the parameters (dataset id, episodes, fps, image size, cameras, pack name), the import, and a check.
- tests on a tiny synthetic dataset written by the test itself.

**Conversion rules:**
- **Frame rate:** frames are resampled to the BerryPicker rate (10 fps) by taking every k-th frame (k = source fps / 10).
- **Images:** resized to 256×256, the size of the other packs. The aspect ratio is not kept (640×480 becomes 256×256), as in the other imported packs.
- **Labels:** `observation.state` (the measured joints) becomes `joint-position`, with LeRobot's joint names, in LeRobot's units: degrees for the arm joints, 0–100 for the gripper.
- **Commands:** the LeRobot `action` (the leader's command) is kept as `lerobot-action`.
- **Episodes:** one demonstration per episode. The number of episodes is a multiple of 5, as the standard split needs.

**The dataset imported:** `lerobot/svla_so101_pickplace`, LeRobot's own SO-101 pick-and-place dataset. It has 50 episodes, 11,939 frames at 30 fps, and two cameras ("up" and "side", 640×480, AV1). All 50 episodes at 10 fps give about 4,000 frames; the other robots' packs have 4,500–5,000. The pack is `ProprioTransfer/so101-svla-pickplace` in the demopacks directory.

**Into the comparisons:** the SO-101 is added to `ROBOTS` in `contact_sheet.py`, so it appears in `ContactSheet_Robots.ipynb` and `Ranges.ipynb`. Its levels:
- L1: the joints, recorded, in degrees;
- L0: not available;
- L2: none;
- L3: after Part C, from the forward kinematics of the MJCF.

---

## Part B: the LeRobot container and the bridge

**The container** (`src/robot/so101/container/`):
- `Dockerfile`: `python:3.12-slim`, `pip install 'lerobot[feetech]==<pinned version>'`. The image holds only LeRobot and the bridge server, and is tagged `berrypicker-lerobot:<lerobot version>`.
- `so101_bridge.py`: a small server inside the container. It owns one `SOFollower` and, optionally, one `SOLeader`. It speaks JSON lines over TCP, with the Python standard library on both sides. The requests are:
  - `connect`, `disconnect`;
  - `read` (the joints of the follower and the leader);
  - `write` (joint goals of the follower);
  - `torque` (on/off);
  - `status` (temperature, current, voltage, errors);
  - `heartbeat`.
- `build.sh`, `run.sh`: build the image and start a container from the values of the machine's exprun (Part E): image tag, ports, devices, and the calibration directory mounted from the host (`~/.cache/huggingface/lerobot/calibration`).
- Calibration and motor setup (`lerobot-setup-motors`, `lerobot-calibrate`) run in the same container, with `run.sh calibrate`.

**BerryPicker side:** `robot/so101/bridge_client.py`, `SO101BridgeClient`. It has the `SO101Driver` interface of the design (`connect`, `read_joints`, `write_joints`, `torque`) and uses only the standard library. Nothing in the BerryPicker venv imports LeRobot.

**The serial port problem on macOS.** Docker on macOS (Docker Desktop, Colima, OrbStack) cannot pass a USB serial device into a container; on Linux `--device /dev/ttyACM0` works. Two options:
1. **Run the container on a Linux machine** to which the arms are connected. BerryPicker connects to the bridge over the network, and the machine exprun names the host. This is the robust option.
2. **On the Mac,** a host-side serial-to-TCP forwarder (`serial_tcp_forwarder.py`, pyserial in the BerryPicker venv, or `socat`) exposes `/dev/tty.usbmodem…` on a port. The bridge opens it as `socket://host.docker.internal:<port>`, with a small subclass of the Feetech port handler that uses `serial.serial_for_url`. The Feetech protocol is request/response, so the extra latency per read must be measured. If a `sync_read` of the six motors takes too long for 10 Hz, use option 1.

The machine exprun chooses between the two (`serial_mode: device | tcp`).

**Docker is not installed on this Mac** (checked 2026-12-07). Installing Docker Desktop or Colima (`brew install colima docker`) is a system change that Lotzi must approve.

**Tests:**
- the client against a fake bridge (a thread in the test);
- the bridge server with a fake `SOFollower`, run in the container by `run.sh test`.

---

## Part C: the SO-101 robot package

As in `DESIGN-LeRobot-SO101.md`, Phases 1–3:
- **`position.py`:**
  - `SO101Position` (a `JointPosition`: five joints in degrees and the gripper 0–100, the units of LeRobot and of the imported pack);
  - `SO101Pose` (x, y, z, roll, pitch, yaw);
  - `SO101Command`.

  Register `"so101"` in `robot/position_factory.py`, and create the robot exprun `data/expruns/robot_so101/follower_00.yaml` (`action_key: joint-position`, `JOINTS`, `POS_MIN`/`POS_MAX`). The imported pack names this exprun.
- **`kinematics.py`:** forward and inverse kinematics on the TheRobotStudio MJCF (`so101_new_calib.xml`, Apache-2.0, cloned next to BerryPicker), and the map from LeRobot degrees to MJCF radians. The FK gives L3 for the imported pack too.
- **`simulated_position_controller.py`:** the strict simulator, with no dependencies.
- **`simulation/mujoco_driver.py`:** the `SO101Driver` interface on MuJoCo. This needs `mujoco` in the BerryPicker venv; it is not there on this Mac, and it has no torch pin. The WidowX AI MuJoCo runtime is moved to `robot/mujoco_runtime.py` and shared, as the design says.
- **`position_controller.py`:** one controller for all three drivers (bridge client, MuJoCo, fake). `moving_time` is turned into interpolated joint goals at the tick rate.

---

## Part D: the safety layer and random movement

**The safety layer** (`robot/so101/safety.py`, `SO101Safety`). Every target goes through it, whatever its source: Xbox, AutoMove, leader or a policy. Its limits come from the robot exprun (`SAFETY:` block), so each arm and each table can have its own. In order:

1. **Joint limits:** each joint stays inside its calibrated range, shrunk by a margin (`joint_margin_deg`). This is checked on the target and on every interpolated step.
2. **Workspace envelope:** forward kinematics of the elbow, the wrist and the gripper tip; every point must be inside a box above the table (`z_min` = table + clearance, `r_max`, the `x`/`y` bounds). A target outside the box is rejected, not clipped.
3. **Collision:** the target and the interpolated path are checked on the MuJoCo model (`mj_collision`) for contacts between the arm, the base and the table.
4. **Speed:** the joint change per tick is at most `max_step_deg`. LeRobot's `max_relative_target`, inside the bridge, is a second, independent limit.
5. **Monitoring** in the bridge, from the Feetech registers: temperature, current, voltage and the tracking error (goal against present position). Above a threshold, the bridge holds the current position, and on a second violation it turns the torque off.
6. **Watchdog:** the bridge expects a command or a heartbeat at least every `watchdog_s` seconds. Otherwise it holds the position, and after a longer time it moves to the rest pose and turns the torque off.
7. **Emergency stop:** a key, or an Xbox button, sends `torque off` directly to the bridge. On every stop, and at the end of a session, the arm goes to the rest pose before the torque is turned off, so it does not fall.

The same layer runs on MuJoCo and on the fake driver (items 1–4), so recipes and limits can be tested without the arm.

**Random movement** (`robot/so101/automove.py`, used by the AutoMove participant as for the WidowX):
- **Joint-space sampling:** sample a target uniformly in the safe joint box; keep it only if it passes items 2–3; otherwise sample again, at most `max_tries` times.
- **The motion:** a minimum-jerk interpolation to the target at a speed drawn from `[v_min, v_max]` (below item 4), a pause of `[dwell_min, dwell_max]`, and a random gripper target on 0–100.
- **Optional Cartesian mode:** sample in the workspace box and use the IK. The joint-space mode covers the joint ranges better, which is what the ranges notebook measures.
- **Expruns:** `data/expruns/automove/automove_so101_random_00.yaml`, with the sampling ranges and the speeds.

**Tests:** the safety layer rejects targets outside the joint limits, below the table and in collision; the step limit holds; AutoMove on the fake driver never sends a target that the safety layer rejects (1000 samples).

---

## Part E: participants, machine configuration and recipes

**The machine configuration (expruns).**
- `data/expruns/robot_so101/`:
  - `follower_00.yaml`: the robot (joints, limits, `SAFETY:` block, rest pose);
  - `bridge_<machine>.yaml`: how to reach the arm on one machine: `host`, `port`, `serial_mode`, `follower_device`, `leader_device`, `follower_id`/`leader_id` (calibration ids), the container `image`, and `container_host` when it runs elsewhere.
- **Machine bindings** in `data/expruns/machine/current_sysdep.template.yaml`, as for the other robots: `so101_robot` (`so101_hardware`, `resources: [so101_robot]`), `so101_leader` (`resources: [so101_leader_robot]`), `simulated_so101`, `mujoco_so101`; `available: false` in the template, and set to true in the machine's sysdep file.

**Participants** (`demonstration/demonstration_participant.py`), the same pattern as the WidowX AI:
- `SO101Participant(kind = hardware | simulated | mujoco)`;
- `SO101LeaderParticipant`, which reads the leader through the bridge and sends its joints, after the safety layer, to the follower participant;
- the existing camera participants (real cameras, `mujoco_cameras`);
- factory entries `so101_hardware`, `so101_simulated`, `so101_mujoco`, `so101_leader`.

The recorded action is `joint-position` (measured) plus `so101-command`, as for the imported pack.

**Collector recipes** (`data/expruns/demonstration_collector/`), one per existing recipe that makes sense:
- `automove_simulated_so101_cameras.yaml`, `automove_mujoco_so101_mujoco_cameras.yaml`, `automove_so101_cameras.yaml` (random movement);
- `xbox_simulated_so101_cameras.yaml`, `xbox_mujoco_so101_mujoco_cameras.yaml`, `xbox_so101_cameras.yaml`;
- `so101_leader_so101_cameras.yaml` (leader–follower).

**Verification:**
- `Verify_SO101.ipynb`: the bridge, a read, a small move, the safety-layer rejections; the same in MuJoCo.
- **End-to-end:** an AutoMove recording of 10 demonstrations on MuJoCo, then on the arm, packed and shown in the contact sheet and the ranges notebook next to the imported pack.

---

## Order

1. **A** (now; no hardware).
2. **C** without the real controller, then **D** on the fake driver and MuJoCo.
3. **B** once Docker or Colima is installed (Lotzi's approval), first on the Mac with the fake follower, then with the arm (serial over TCP, or a Linux host).
4. **E**, first the simulated and MuJoCo recipes, then the hardware and the leader.

## Decisions

- **2026-12-07 (Lotzi): the container and the arms run on a Linux machine;** the USB serial devices are passed into the container (`--device`). Docker is not installed on the Mac, and it is not needed there. The serial-over-TCP option of Part B stays only as a fallback.
- **Where the code is written:** the Dockerfile, the bridge server, the BerryPicker client and their tests are written and tested here, against a fake follower that needs neither Docker nor the arm. The Linux machine only builds the image and runs it. The workspace for that machine is `ProprioTransfer-linux.code-workspace` in the paper repository, with the paper, BerryPicker and ExpRunFlow.
