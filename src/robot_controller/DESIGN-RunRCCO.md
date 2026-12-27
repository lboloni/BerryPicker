# Running a trained robot controller

`Run_RCCO.ipynb` lets a controller trained by `Train_RCCO` drive a robot. A trained controller can ask for anything, so everything it asks for is checked, and the arm moves only in small moves, each after a press of a button.

| File | Role |
|---|---|
| `Run_RCCO.ipynb` | loads the exp/run, starts the robot, shows the panel, saves the video |
| `run_panel.py` | `RunPanel`: the buttons, the image, the table (ipywidgets) |
| `rcco_runner.py` | `RCCORunner`: look, checks, steps. `create_runner` builds it from the exp/runs |
| `robot_adapters.py` | `WidowXAdapter`: what differs between the robots |
| `data/expruns/robot_controller_run/` | the controller, the robot, the cameras, all the limits |

The robot and the cameras are participants of a `DemonstrationRecorder`, as in `Collect_Demonstration.ipynb`; the runner adds a participant which gives the commands of the controller. So every run is recorded as a demonstration, one entry per step. The annotation `rcco` has what was pressed and what the controller wanted. The pauses are not recorded.

## A move

The controller predicts the next 0.1 s, a few mm. A press of *Move some more* repeats look, checks and one step, until the arm has travelled the distance of the slider or turned by the proportional angle, or the time is over (the controller wants to stay), a check fails, the controller asks for the gripper, or STOP is pressed. Then the arm stands still with the motors on.

The gripper has its own button; it is offered when the predicted opening crosses one of two limits. The user may also ignore the request and move on. *Look again* repeats the look without moving, for instance after the scene was changed.

**The next command is the last command + (prediction - measured position)**, in joints. The controller has learned measured positions, and the measured real arm hangs below its command: with the prediction itself as the command it would sink at every step. The change is made shorter until the step is inside the limits, then converted to a pose of the gripper with the forward kinematics, because the safe area checks poses. Cutting in joints and not in roll, pitch, yaw avoids their jumps when the gripper points straight down.

## Real or simulated

The robot exp/run has the field `simulated`, false by default. It selects the `limits`. A real robot starts only with a safe area and after the user typed its name; it moves at half speed, in shorter steps, and never runs without the user (*Run* exists only in the simulator, where it also moves the gripper by itself).

## Checks

| Check | If it fails |
|---|---|
| controller trained for this robot, same fields | nothing starts |
| real robot: safe area, confirmation | nothing starts |
| the camera gives images | the robot does not start |
| parked pose, motor temperatures (`start_robot`) | the robot does not start |
| age of the image | the arm holds |
| the prediction is finite, inside the joint limits of the exp/run | the arm holds |
| step limits | the step is made shorter |
| the target is in the safe area and reachable in one step | the arm holds |
| the arm is near its last command (`max_deviation`) | the arm holds |
| `max_steps` | the arm holds |
| the measured position is in the safe area (`SafeAreaController.move`) | the arm parks, the run ends |
| any exception during a step | the arm parks, the run ends |

Not checked: the fingertips and the body of the gripper; the safe area has only one point. This is needed before a trained controller drives the real arm.

If the kernel dies, nobody parks the arm. It holds its last position with the motors on.

## Another robot

A new class in `robot_adapters.py`, a robot exp/run with `simulated`, a collection recipe with the robot and the cameras, and a `robot_controller_run` exp/run. An AL5D has no safe area and does not measure its position, so a real one is refused.

## Tests

`src/test/robot_controller/test_rcco_runner.py`: every check, with a fake robot.
