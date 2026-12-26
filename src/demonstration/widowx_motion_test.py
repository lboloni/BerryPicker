"""Motion test of the WidowX 250s: soft start from the cradle, a few cm to the front and
back, soft stop on the cradle, recorded as a freeform demonstration.

MOVES THE REAL ROBOT, unless started with --gazebo (then run_gazebo.py must be running).
Clear the space in front of the arm and keep a hand on the power switch.
Run it in the ROS environment (src/robot/widowx/INSTALL-WIDOWX.md):

    python src/demonstration/widowx_motion_test.py
"""

import argparse
from datetime import datetime
import pathlib
import subprocess
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

import cv2
from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

from demonstration import Demonstration
from demonstration_recorder import DemonstrationRecorder
from robot.widowx.simulation.run_gazebo import (
    _require_ros2, _ros_names, _stop_process, _wait_for_ros_name)


def start_driver():
    """The Interbotix driver of the real arm."""
    ros2 = _require_ros2()
    if "/wx250s/get_robot_info" in _ros_names(ros2, "service"):
        raise RuntimeError("The driver of the arm is already running; check that the arm is "
                           "parked, then stop it: pkill -INT -f xsarm_control.launch.py")
    driver = subprocess.Popen(
        [ros2, "launch", "interbotix_xsarm_control", "xsarm_control.launch.py",
         "robot_model:=wx250s", "use_rviz:=false"], start_new_session=True)
    _wait_for_ros_name(ros2, "service", "/wx250s/get_robot_info", 30.0, driver)
    return driver


def collect(run):
    collection_exp = Config().get_experiment("demonstration_collector", run)
    machine_exp = Config().get_experiment("machine", "current")
    spec = collection_exp["demonstration"]
    exp_target = Config().get_experiment(spec["exp"], spec["run"])
    name = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    demo_dir = pathlib.Path(exp_target.data_dir(), name)
    demo_dir.mkdir()
    demonstration = Demonstration(exp_target, name)
    recorder = DemonstrationRecorder.create(
        collection_exp, machine_exp, demonstration, demo_dir)
    recorder.run()
    demonstration.move_to_video(delete_img_files=True)
    return demonstration


def check_videos(demonstration):
    """Every step has an image from every camera."""
    steps = demonstration.metadata["maxsteps"]
    for camera in demonstration.metadata["cameras"]:
        path = demonstration.get_video_path(camera)
        frames = int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"{path}: {frames} frames")
        assert frames == steps, f"{camera} does not have a frame for every step"


def check(demonstration):
    """The measured arm went to the front and came back."""
    route = Config().get_experiment("automove", "automove_widowx_front_back_00")
    front, back = route["pose"]["x"]["sequence"]
    poses = [annotation["widowx"]["pose"] for annotation in demonstration.annotations]
    x, z = [pose["x"] for pose in poses], [pose["z"] for pose in poses]
    print(f"steps {len(x)}, x: start {x[0]:.3f}, front {max(x):.3f}, end {x[-1]:.3f}, "
          f"z: {min(z):.3f} to {max(z):.3f}")
    # the automove accepts a waypoint from 7 mm away
    assert abs(max(x) - front) < 0.015, "the arm did not reach the front"
    assert abs(x[-1] - back) < 0.015, "the arm did not come back"
    # the real arm sags about 2 cm under its weight
    assert min(z) > route["pose"]["z"]["fixed"] - 0.04, "the arm sank"
    check_videos(demonstration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gazebo", action="store_true", help="use the running simulation")
    if parser.parse_args().gazebo:
        check(collect("motion_test_gazebo_widowx_gazebo_cameras"))
    else:
        driver = start_driver()
        # after an exception the driver is left running: it may still be holding the arm
        demonstration = collect("motion_test_widowx_cameras")
        _stop_process(driver)
        check(demonstration)
    print("MOTION TEST PASSED")


if __name__ == "__main__":
    main()
