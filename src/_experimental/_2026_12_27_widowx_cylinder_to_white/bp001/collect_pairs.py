"""Record the pair set: the robot and the red cylinder placed independently of each other.

From each demonstration of the pack with the image sets: 10 poses of the robot, which form 5 pairs.
Each pose is seen twice without the cylinder and with it at 8 places, the same for both poses of
the pair. Start views/run_gazebo_views.py first; in the humble container:

    python collect_pairs.py record --out <directory> --pairs 1     (1: smoke test, 5: all)
    python collect_pairs.py pack --out <directory> --name <demopack>

record continues where it stopped: a pair which is complete is skipped.
"""

import argparse
import collections
import json
import pathlib
import random
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path[:0] = [str(SRC), str(SRC / "demonstration"), str(HERE.parent / "views")]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

SEED = 73017
SOURCE = "widowx-cylinder-white-area-views"
POSES = 10
# the pairs of poses, in the order of the recording: the smoke test uses only the first one
PAIRS = [(2, 7), (0, 5), (1, 6), (3, 8), (4, 9)]
# where the center of the cylinder may be: the start region and the white area
REGIONS = [{"x": (0.24, 0.36), "y": (-0.15, -0.03)}, {"x": (0.2124, 0.3876), "y": (0.0424, 0.2176)}]
PLACES_IN_REGION = 4
HEIGHT = 0.0127
AWAY = (3.0, -3.0)  # behind the camera
TOPICS = "/berrypicker/gazebo/"
IMAGES = {"wide": "camera_0/image_raw", "high": "camera_high/image_raw", "wrist": "wrist_camera/image_raw"}
# the joints of the robot in Gazebo, in the order of the action joint-position; the gripper is the left finger,
# as get_finger_position() of Interbotix
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "left_finger"]


def draw_places(rng):
    """8 places, 4 in each region."""
    return [[round(rng.uniform(*region[axis]), 4) for axis in "xy"]
            for region in REGIONS for _ in range(PLACES_IN_REGION)]


def make_plan():
    """For each demonstration its 5 pairs: the joints of the two poses and the 8 places."""
    pack = pathlib.Path(Config()["demopacks_path"], SOURCE).expanduser()
    rng = random.Random(SEED)
    plan = {}
    for demo in sorted(path for path in pack.iterdir() if path.is_dir()):
        steps = yaml.load((demo / "_annotation.yaml").read_text(), yaml.CSafeLoader)
        free = [step["widowx"] for step in steps if not step["cylinder"]["held"]]
        poses = [free[int((i + 0.5) * len(free) / POSES)] for i in range(POSES)]
        plan[demo.name] = [
            {"poses": pair, "joints": [poses[i]["joint_positions"] for i in pair],
             "places": draw_places(rng)} for pair in PAIRS]
    return plan


class Simulator:
    """The last images and true poses of the simulator, by simulator time."""

    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image, JointState

        context = rclpy.Context()
        rclpy.init(context=context)
        node = rclpy.create_node("berrypicker_collect_pairs", context=context)
        self.data = {name: collections.deque(maxlen=20) for name in (*IMAGES, "cylinder", "gripper", "joints")}
        for name, topic in IMAGES.items():
            node.create_subscription(Image, TOPICS + topic, lambda m, n=name: self._add(n, m), 10)
        for name, topic in (("cylinder", "red_cylinder/pose"), ("gripper", "gripper/pose")):
            node.create_subscription(Odometry, TOPICS + topic, lambda m, n=name: self._add(n, m), 100)
        node.create_subscription(JointState, "/widowx_gazebo/joint_states", lambda m: self._add("joints", m), 100)
        executor = rclpy.executors.SingleThreadedExecutor(context=context)
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()

    def _add(self, name, message):
        self.data[name].append((message.header.stamp.sec + 1e-9 * message.header.stamp.nanosec, message))

    def _wait(self, ready, what):
        deadline = time.monotonic() + 10
        while not (result := ready()):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Timed out waiting for {what}")
            time.sleep(0.005)
        return result

    def nearest(self, name, when):
        """The message closest to the time of an image."""
        return min(list(self.data[name]), key=lambda item: abs(item[0] - when))[1]

    def pose(self, name, when):
        """The true pose at the time of an image."""
        return self.nearest(name, when).pose.pose

    def joints(self, when):
        """The true joints at the time of an image."""
        message = self.nearest("joints", when)
        return [dict(zip(message.name, message.position))[name] for name in JOINTS]

    def now(self):
        return self.data["gripper"][-1][0]

    def put_cylinder(self, place):
        """What happens to the cylinder there is not considered: the image is taken as it is."""
        subprocess.run(["gz", "model", "-m", "red_cylinder", "-x", str(place[0]), "-y", str(place[1]),
                        "-z", str(HEIGHT), "-R", "0", "-P", "0", "-Y", "0"], check=True)

    def next_images(self):
        """The next image of each camera, taken at the same time."""
        now = self.now()

        def together():
            for t, high in list(self.data["high"]):
                others = {name: [m for s, m in list(self.data[name]) if abs(s - t) < 0.05]
                          for name in ("wide", "wrist")}
                if t > now and all(others.values()):
                    return t, {"high": high, **{name: found[0] for name, found in others.items()}}
        return self._wait(together, "the images")


def record_pair(simulator, robot, pair, directory):
    import cv2
    from cv_bridge import CvBridge

    directory.mkdir(parents=True, exist_ok=True)
    situations = []
    for pose_index, joints in zip(pair["poses"], pair["joints"]):
        robot._transition(joints)
        simulator.put_cylinder(AWAY)
        # None: without the cylinder, two images one after the other
        for place_index, place in [(None, AWAY), (None, AWAY), *enumerate(pair["places"])]:
            if place_index is not None:
                simulator.put_cylinder(place)
            when, images = simulator.next_images()
            name = f"{len(situations):02d}"
            for camera, message in images.items():
                assert cv2.imwrite(str(directory / f"{name}_{camera}.png"),
                                   CvBridge().imgmsg_to_cv2(message, "bgr8"), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            state, gripper = robot.get_state(), simulator.pose("gripper", when)
            cylinder = simulator.pose("cylinder", when).position
            q = gripper.orientation
            situations.append({
                "pose_index": pose_index, "place_index": place_index, "time": when,
                "joints": simulator.joints(when),
                "ee_pose": state["pose"], "cylinder": [cylinder.x, cylinder.y, cylinder.z],
                "gripper": [gripper.position.x, gripper.position.y, gripper.position.z],
                "gripper_orientation": [q.x, q.y, q.z, q.w]})
    (directory / "pair.json").write_text(json.dumps({**pair, "situations": situations}))  # last: complete


def record(out, pairs, demos):
    from demonstration_participant import WidowXCommand
    from robot.widowx import PositionController

    simulator = Simulator()
    robot = PositionController(Config().get_experiment("robot_widowx", "position_controller_gazebo_wx250s_00"))
    robot.exp["transition_time"] = 2.0
    robot.start_robot()
    robot.move(WidowXCommand(robot.get_position(), "release", 0.5))
    robot._transition(robot.exp["READY_JOINTS"])
    for demo, plan in list(make_plan().items())[:demos]:
        for number, pair in enumerate(plan[:pairs]):
            directory = out / demo / f"pair_{number}"
            if (directory / "pair.json").exists():
                continue
            started = time.monotonic()
            record_pair(simulator, robot, pair, directory)
            print(f"{demo} pair {number}: {time.monotonic() - started:.1f} s", flush=True)
    robot.stop_robot()


def pack_demonstration(source, target):
    """The recorded pairs of one demonstration as a demonstration with the image sets."""
    import cv2
    from scipy.spatial.transform import Rotation
    from collect_views import CAMERAS
    from make_views import cut_views

    target.mkdir()
    actions, annotations = [], []
    fields = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]

    def write(name, view):
        assert cv2.imwrite(str(target / f"{len(actions):05d}_{name}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 95])

    for directory in sorted(source.glob("pair_*")):
        pair = json.loads((directory / "pair.json").read_text())
        for number, situation in enumerate(pair["situations"]):
            wide, high, wrist = (cv2.imread(str(directory / f"{number:02d}_{camera}.png")) for camera in IMAGES)
            pose = np.array(situation["gripper"]), Rotation.from_quat(situation["gripper_orientation"])
            place_index = situation["place_index"]
            if place_index is None:
                # D without the cylinder is cut at each of the places where it stands in the others
                place_pixels = []
                for index, place in enumerate(pair["places"], 1):
                    views, center, fingers = cut_views(wide, high, wrist, [*place, HEIGHT], *pose)
                    write(f"viewD{index}", views["D"])
                    place_pixels.append(center.tolist())
                    if index == 1:
                        first = views
                views, center = first, None
            else:
                views, center, fingers = cut_views(wide, high, wrist, situation["cylinder"], *pose)
            for letter, view in views.items():
                write(f"view{letter}", view)
            annotations.append({
                "pose_index": situation["pose_index"], "place_index": place_index,
                "pair_index": int(directory.name.split("_")[1]), "place": pair["places"],
                "place_pixels": place_pixels,
                "cylinder": None if place_index is None else situation["cylinder"],
                "gripper": situation["gripper"], "ee_pose": situation["ee_pose"],
                "crop_centers": {"viewD": None if center is None else center.tolist(), "viewE": fingers.tolist()}})
            actions.append({"joint-position": dict(zip(fields, situation["joints"]))})
    metadata = {"cameras": CAMERAS, "maxsteps": len(actions), "stored_as_images": True, "stored_as_video": False}
    for name, content in (("metadata", metadata), ("action", actions), ("annotation", annotations)):
        (target / f"_{name}.yaml").write_text(yaml.dump(content, Dumper=yaml.CSafeDumper))
    return len(actions)


def pack(out, name):
    from concurrent.futures import ProcessPoolExecutor
    from collect_views import write_pack_yaml

    target = write_pack_yaml(name, "The pair set of the report BP-001: the robot and the red cylinder "
                                   "placed independently of each other, in the image sets A to F")
    demos = sorted(path for path in out.iterdir() if path.is_dir())
    with ProcessPoolExecutor(10) as pool:
        steps = list(pool.map(pack_demonstration, demos, [target / demo.name for demo in demos]))
    print(f"{len(demos)} demonstrations, {sum(steps)} situations in {target}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["record", "pack"])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--demos", type=int, help="only the first ones")
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.command == "record":
        record(args.out, args.pairs, args.demos)
    else:
        pack(args.out, args.name)


if __name__ == "__main__":
    main()
