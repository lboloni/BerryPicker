"""Record the true pose of an object in Gazebo, and whether the robot holds it."""
import math
import random
import subprocess
import threading
import time

import numpy as np

from demonstration_participant import DemonstrationParticipant, DemonstrationSample


def place_random_object(spec, demonstration):
    """Put the object at a random place, recorded in the metadata of the demonstration.
    spec: random_object of the collection recipe."""
    x, y = random.uniform(*spec["x"]), random.uniform(*spec["y"])
    subprocess.run(["gz", "model", "-m", spec["name"], "-x", f"{x:.4f}", "-y", f"{y:.4f}",
                    "-z", str(spec["z"]), "-R", "0", "-P", "0", "-Y", "0"], check=True)
    demonstration.metadata["object_start"] = {"name": spec["name"], "x": round(x, 4), "y": round(y, 4)}
    print(demonstration.metadata["object_start"])


def pushes(states, finger):
    """The directions in which the finger pushes the object, one row for each contact."""
    result = []
    for state in states:
        # the direction of the normal depends on which of the two is the first
        for name, sign in ((state.collision1_name, 1), (state.collision2_name, -1)):
            if finger in name:
                result += [[sign * n.x, sign * n.y, sign * n.z] for n in state.contact_normals]
    return np.array(result).reshape(-1, 3)


def is_held(states, fingers):
    """Held: the two fingers push the object from opposite sides. It may still stand on the
    table. Two fingers on the same side, pushing it or pressing on its top, do not hold it."""
    left, right = (pushes(states, finger) for finger in fingers)
    return bool((left @ right.T < -0.7).any())


class GazeboObjectParticipant(DemonstrationParticipant):
    """Adds the annotation {pose, held, age}; the pose in the frame of the robot base."""

    def __init__(self, name, spec, exp):
        super().__init__(name, spec, exp)
        self.pose = self.contacts = None
        self.pose_time = 0.0

    def start(self, context):
        import rclpy
        from gazebo_msgs.msg import ContactsState
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor

        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("berrypicker_gazebo_object", context=self.context)
        self.node.create_subscription(Odometry, self.exp["pose_topic"], self._on_pose, 1)
        self.node.create_subscription(ContactsState, self.exp["contact_topic"], self._on_contacts, 1)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + self.exp["startup_timeout"]
        while self.pose is None or self.contacts is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"No data from {self.exp['pose_topic']} and {self.exp['contact_topic']}")
            time.sleep(0.02)

    def _on_pose(self, message):
        self.pose, self.pose_time = message.pose.pose, time.monotonic()

    def _on_contacts(self, message):
        self.contacts = message.states

    def update(self, context, dt):
        pass

    def get_state(self):
        age = time.monotonic() - self.pose_time
        if age > self.exp["max_age"]:
            raise RuntimeError(f"The pose of the object is {age:.1f} s old")
        p, q = self.pose.position, self.pose.orientation
        return {
            "pose": {
                "x": p.x, "y": p.y, "z": p.z,
                "roll": math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x**2 + q.y**2)),
                "pitch": math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))),
                "yaw": math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2)),
            },
            "held": is_held(self.contacts, self.exp["fingers"]),
            "age": age,
        }

    def sample(self, context):
        return DemonstrationSample(telemetry=self.get_state())

    def stop(self, context):
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()
        self.context.shutdown()
