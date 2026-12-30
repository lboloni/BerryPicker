"""Record the fixed, the high resolution and the wrist camera, and the true poses of the cylinder and of
the gripper, while the program of collect_scripted.py does the task. Start run_gazebo_views.py
first. One directory for each seed; make_views.py makes the image sets from it.

Every image is saved: if one is missing at the end of an episode, the program stops with an error,
and the episode has no poses.json.

    python capture_views.py --out <directory> --episodes 5
"""

import argparse
import json
import pathlib
import queue
import subprocess
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
TOPICS = "/berrypicker/gazebo/"
IMAGES = {"wide": "camera_0/image_raw", "high": "camera_high/image_raw",
          "wrist": "wrist_camera/image_raw"}
POSES = {"cylinder": "red_cylinder/pose", "gripper": "gripper/pose"}
PERIOD = 0.1  # seconds of simulator time between two images of a camera


def image_times(directory, name):
    """The simulator time of every saved image of a camera, and its file."""
    return {float(path.stem.split("_")[1]): path for path in sorted(directory.glob(f"{name}_*.jpg"))}


def step_times(demo):
    """The simulator time of every step of a demonstration."""
    import yaml
    return [step["gazebo_cameras"]["views"]["gazebo_camera_0"]["source_timestamp"]
            for step in yaml.load((demo / "_annotation.yaml").read_text(), yaml.CSafeLoader)]


def check_complete(directory, steps):
    """An exception if the steps repeat or skip an image, or if a camera has a gap or does
    not cover all the steps."""
    for before, after in zip(steps, steps[1:]):
        if abs(after - before - PERIOD) > PERIOD / 2:
            raise RuntimeError(f"{directory}: the steps have the images of {before} and {after}")
    for name in IMAGES:
        times = list(image_times(directory, name))
        for before, after in zip(times, times[1:]):
            if after - before > 1.5 * PERIOD:
                raise RuntimeError(f"{directory}: no image of {name} between {before} and {after}")
        if times[0] > steps[0] + PERIOD / 2 or times[-1] < steps[-1] - PERIOD / 2:
            raise RuntimeError(f"{directory}: the images of {name} do not cover all the steps")


def do_task(seed, out):
    """The task as in collect_scripted.py; its own recording goes to out/demonstrations."""
    sys.path.append(str(HERE.parent))
    import collect_scripted
    results = pathlib.Path(out, "demonstrations")
    results.mkdir(parents=True, exist_ok=True)
    collect_scripted.Config().set_results_path(results)
    collect_scripted.collect(seed, "automove_gazebo_widowx_cylinder_views")


def capture(seed, out):
    import cv2
    from cv_bridge import CvBridge
    from nav_msgs.msg import Odometry
    import rclpy
    from sensor_msgs.msg import Image

    directory = pathlib.Path(out, f"seed_{seed:03d}")
    directory.mkdir()
    poses = {name: [] for name in POSES}
    rclpy.init()
    node = rclpy.create_node("berrypicker_capture_views")

    def seconds(message):
        return message.header.stamp.sec + 1e-9 * message.header.stamp.nanosec

    # receiving only fills the queue, so slow saving does not delay it
    images = queue.Queue()

    def save_images():
        while True:
            name, message = images.get()
            cv2.imwrite(str(directory / f"{name}_{seconds(message):09.3f}.jpg"),
                        CvBridge().imgmsg_to_cv2(message, "bgr8"), [cv2.IMWRITE_JPEG_QUALITY, 95])
            images.task_done()

    def on_pose(name, message):
        p, q = message.pose.pose.position, message.pose.pose.orientation
        poses[name].append([seconds(message), p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    for name, topic in IMAGES.items():
        node.create_subscription(Image, TOPICS + topic, lambda m, n=name: images.put((n, m)),
                                 10)  # a number is the queue depth, with reliable delivery
    for name, topic in POSES.items():
        node.create_subscription(Odometry, TOPICS + topic, lambda m, n=name: on_pose(n, m), 1000)
    for _ in range(4):
        threading.Thread(target=save_images, daemon=True).start()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        subprocess.run([sys.executable, __file__, "--out", str(out), "--seed", str(seed)], check=True)
    finally:
        executor.shutdown()
        rclpy.shutdown()
    images.join()
    demo = sorted(pathlib.Path(out).glob("demonstrations/demonstration/*/2*"))[-1]
    check_complete(directory, step_times(demo))
    (directory / "poses.json").write_text(json.dumps(poses))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, help="used internally: do the task once")
    args = parser.parse_args()
    if args.seed is not None:
        do_task(args.seed, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.first_seed, args.first_seed + args.episodes):
        # one process for each: Interbotix and rclpy start once per process
        if args.episodes == 1:
            capture(seed, args.out)
        else:
            subprocess.run([sys.executable, __file__, "--out", str(args.out), "--episodes", "1",
                            "--first-seed", str(seed)], check=True)


if __name__ == "__main__":
    main()
