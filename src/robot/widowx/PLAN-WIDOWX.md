# PLAN: the WidowX 250s robot

What is still to be done for the Interbotix **WidowX 250s** (`robot/widowx`). The implemented system is described in `DESIGN-WIDOWX.md`; when an item here is implemented, its description moves there.

**Status (2026-12-23):** nothing in this document is implemented.

| | Item | State |
|---|---|---|
| §1 | Safe area with feedback | designed; the limits have to be measured on the table |
| §2 | Checks on the real robot | the gamepad should wait for §1 |
| §3 | Smaller items | ideas, not decided |

## 1. Safe area: a wrapper around the robot controller, with feedback

### 1.1 Goal

Whatever controls the robot (gamepad, automove, later a learned controller), the end effector stays inside a safe area. A command that leaves it is not executed, and the person at the robot gets a signal, in a way that can be configured. The safe area describes the surroundings of the robot (table, cameras). It is independent of the workspace of an automove, which describes a task: the automove may use a small part of the safe area, or ask for more and be limited by it.

Today there is no such place: `POSE_MIN` / `POSE_MAX` are the representable range (z down to -0.20, also used to normalize poses), checked in `move`, `can_reach` and `move_pose_by_clamped`.

### 1.2 Three parts

```
control tool -> SafeAreaController -> PositionController -> Interbotix
     |                 |
     +--> Feedback <---+      (rumble, beep, print)
```

| Part | Question it answers | Configured in |
|---|---|---|
| Safe area | Is this pose allowed? | the robot exp/run, machine settings |
| `SafeAreaController` (wrapper) | What happens to a command? | - |
| `Feedback` | How is the person told? | the exp/run of the control tool |

**Safe area**, `src/robot/safe_area.py`. One method, `violation(pose)`, returns `None` or a text. The first shape is a box; another shape is another class with the same method.

```python
class SafeBox:
    def __init__(self, exp_area):
        self.limits = {f: exp_area[f] for f in ("x", "y", "z")}

    def violation(self, pose):
        out = [f"{f} {pose[f]:.2f}" for f, (low, high) in self.limits.items()
               if not low <= pose[f] <= high]
        return "OUTSIDE SAFE AREA: " + " ".join(out) if out else None
```

**Wrapper**, in the same file:

```python
class SafeAreaController:
    def __init__(self, controller, area):
        self.controller, self.area = controller, area
        self.feedback = None              # attached by the control tool
        self.reject_reason = None
        start = controller.POSE(controller.exp)       # POSE_DEFAULT, the ready pose
        if area.violation(start):
            raise ValueError(f"The ready pose is not in the safe area: {area.violation(start)}")

    def __getattr__(self, name):          # start, stop, get_position, get_target, exp...
        return getattr(self.controller, name)

    def can_reach(self, pose, check_speed=False):     # a question: no signal
        self.reject_reason = self.area.violation(pose)
        if self.reject_reason:
            return False
        self.reject_reason = "NOT REACHABLE"
        return self.controller.can_reach(pose, check_speed)

    def move(self, command, **kwargs):                # a command: signal, and hold the position
        if isinstance(command, self.POSE):
            command = self.COMMAND(command)
        reason = self.area.violation(command.pose)
        if reason:
            if self.feedback:
                self.feedback.signal(reason)
            command = self.COMMAND(self.get_target(), command.gripper_action,
                                   command.gripper_pressure)
        self.controller.move(command, **kwargs)

    def move_joint_positions(self, *args, **kwargs):
        raise NotImplementedError("Joint moves are not checked against the safe area")

    move_cartesian = move_joint_positions
```

A command outside the area keeps the last safe position; its gripper action is still executed. The start and the stop pass through the sleep pose, outside the area; they run inside the wrapped controller and are not checked, as intended.

**Feedback**, `src/remote_control/feedback.py`:

```python
class Feedback:
    def __init__(self, kinds, joystick=None):
        self.kinds, self.joystick, self.last = kinds, joystick, None

    def signal(self, reason):             # every tick while the command is refused
        if "rumble" in self.kinds:
            self.joystick.rumble(milliseconds=200)
        if self.last is None:             # only when it begins
            if "beep" in self.kinds:
                print("\a", end="", flush=True)
            if "print" in self.kinds:
                print(reason, flush=True)
        self.last = reason

    def clear(self):                      # the commands are accepted again
        if self.last and "print" in self.kinds:
            print("OK", flush=True)
        self.last = None
```

A new kind of signal (a sound file, a light) is one more `if`. `beep` is the terminal bell; whether it is audible depends on the terminal.

### 1.3 How each tool uses it

- **Gamepad**: asks `can_reach` first, with the full, half and quarter steps, so its target never leaves the area; when all are refused it calls `feedback.signal(reject_reason)`, otherwise `feedback.clear()`. This replaces the rumble and the prints that are now inside the gamepad controller, so an unreachable pose and the edge of the area give the same buzz, with a different text.
- **Automove**: `can_reach` is False outside, so it samples only waypoints inside; if its workspace has no common part with the safe area, it stops with its existing "could not sample" error.
- **Any other tool**: needs no code of its own; `move` protects the robot and signals.

### 1.4 Changes to the existing code

1. `WidowXParticipant.__init__`: wrap the controller if `exp["safe_area"]` is set. `sample` records `controller.get_target()` as the pose of the action, so that the demonstration contains what was executed, not a refused command.
2. `WidowXXboxEndEffectorLeaderParticipant.start`: create the `Feedback` with the joystick, give it to the gamepad controller and to the wrapper.
3. Gamepad controller: as in §1.3.
4. `type(controller).POSE` / `.COMMAND` becomes `controller.POSE` / `.COMMAND` in `WidowXParticipant` and in the gamepad and automove controllers, since the type is now the wrapper.

WidowX first. The WidowX AI has the same interface and can be wrapped the same way, except for its leader arm, which sends joints.

### 1.5 Configuration

Shared defaults: `safe_area: null` in `_defaults_robot_widowx.yaml`, and in `widowx_xbox_end_effector_controller_00.yaml`

```yaml
feedback: [rumble, print]       # any of rumble, beep, print
```

The area belongs to the table, so it goes to the machine settings, `settings/experiment-config/glassy/robot_widowx/position_controller_wx250s_00_sysdep.yaml`, and to the one of the Gazebo run for the tests:

```yaml
safe_area:       # m, end effector in the frame of the robot base; TO BE MEASURED on the table
  type: box
  x: [..., ...]
  y: [..., ...]
  z: [..., ...]
```

### 1.6 Limits

- Only the position of the end effector is checked: not the fingertips of a tilted gripper, the elbow, the cameras, or the arm against itself. The lowest z must leave room for the fingertips.
- The real arm sags about 1 cm. The automove steps from the measured pose, so a waypoint within about 1 cm of the edge can end its episode with an error. This is on the safe side.
- A diagonal step at the edge is refused as a whole; the arm does not slide along the edge.
- With `safe_area: null` there is no protection. Notebooks that create a `PositionController` themselves (`Verify_Robot_WidowX.ipynb`, `Run_BehaviorCloning.ipynb`) are not protected.

### 1.7 Tests

1. Unit tests with the fake robot: inside passes; outside `can_reach` is False without a signal, `move` holds the position, executes the gripper action and signals; start and stop work with the sleep pose outside; `Feedback` repeats the rumble and prints once.
2. Gazebo, with an example area: push the gamepad against each of the six sides (buzz, text, the arm can go back); an automove with a workspace larger than the area stays inside it.
3. Real robot, with the measured area: at half speed, hand on the power switch, each side slowly, the table last.

## 2. Checks on the real robot

On glassy, hand on the power switch. Start and stop are already tested (`DESIGN-WIDOWX.md` §8, §10.6).

1. **Automove**: one episode of `automove_widowx_cameras` with half velocities, with the workspace of the automove clear.
2. **Gamepad**, after §1: `xbox_widowx_cameras`, every control gently, including the D-pad; then an infeasible step near full stretch (skipped with a rumble, `DESIGN-WIDOWX.md` §4.2). The real arm lags behind its commands, which Gazebo does not show, so check that the 10 % speed margin is enough.

## 3. Smaller items

- **Home button from far away**: it asks for the whole way in one step and is refused. It could move the target a small step per tick towards the starting pose (`move_pose_towards`), until it arrives or a stick is moved.
- **Failed USB camera**: `CameraController.update` skips a failed read and keeps the last image, so a camera that fails during a collection is recorded as a frozen image. It should raise after a time without a new image, like `max_frame_age` of the ROS cameras.
- **ROS 2 Jazzy**: ROS 2 Humble is end of life in May 2027; see "Longer term" in `INSTALL-WIDOWX.md`.
