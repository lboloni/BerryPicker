"""End-effector pose of the AL5D, computed from its recorded position fields.

The AL5D datasets record the position as the six fields of
``robot.al5d.RobotPosition``: height, distance, heading, wrist_angle,
wrist_rotation and gripper, in inches, degrees and 0-100. This module turns
them into an end-effector pose with the fields of ``WidowXPose``
(x, y, z, roll, pitch, yaw) plus the gripper opening, in metres and radians.

The plan is in the paper repository (paper-RAS2027-ProprioTransfer),
``design/historic/DESIGN-RedesignedPaper-Cluj-2026-12.md``, section "Plan: the
end-effector pose of the AL5D".

The module does not import BerryPicker. It reads the field dictionaries as
they are recorded (``rc-position-target``) and copies the two link lengths of
``PositionController.ik_shoulder_elbow_wrist``.

Conventions:
- frame: origin on the base rotation axis, at table height; z up; x along
  heading 0; y towards positive heading (assumed counterclockwise seen from
  above, see ``AL5DGeometry.heading_sign``);
- the tool point is the middle of the fingertips;
- roll, pitch, yaw are fixed-axis angles of the tool frame, whose x axis
  points along the gripper. A gripper pointing straight down has pitch +pi/2;
- gripper is the recorded value divided by 100, on [0, 1].

Two functions compute the same pose:
- ``ee_pose`` is the closed form from the fields (the one to use);
- ``ee_pose_by_fk`` goes through the joint angles of the inverse kinematics and
  a forward kinematics chain. It exists only to check ``ee_pose``.
"""

from dataclasses import dataclass
from math import acos, atan2, cos, radians, sin, sqrt

import numpy as np

INCH = 0.0254  # metres

FIELDS = ("height", "distance", "heading", "wrist_angle", "wrist_rotation", "gripper")
EE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


@dataclass(frozen=True)
class AL5DGeometry:
    """The dimensions and offsets of one AL5D arm.

    The link lengths are those of the inverse kinematics in BerryPicker and of
    the gdepaepe/al5d_description URDF. The other values are NOT yet measured
    on our arm; the defaults are estimates (see the design document).
    """

    # shoulder axis to elbow axis, inches (A in ik_shoulder_elbow_wrist)
    upper_arm_in: float = 5.75
    # elbow axis to wrist axis, inches (B in ik_shoulder_elbow_wrist)
    forearm_in: float = 7.375
    # wrist axis to the tool point, metres. Estimate: 3.375 in (MarsUniversity
    # notes); the URDF suggests 0.075-0.10 m. To be measured.
    tool_length_m: float = 0.0857
    # height of the shoulder axis above the table, metres. Estimate from the
    # URDF (0.049 + 0.022). To be measured.
    shoulder_height_m: float = 0.071
    # wrist_rotation value (degrees) at which the gripper is level. Guess: the
    # default position. To be measured.
    roll_zero_deg: float = 75.0
    # +1 if a positive heading turns the arm counterclockwise seen from above.
    # To be checked on the arm.
    heading_sign: float = 1.0


DEFAULT_GEOMETRY = AL5DGeometry()


def _as_values(position):
    """Accept a field dictionary or an object with a ``values`` dictionary."""
    values = position if isinstance(position, dict) else position.values
    missing = [f for f in FIELDS if f not in values]
    if missing:
        raise KeyError(f"AL5D position lacks the fields {missing}")
    return values


def ee_pose(position, geometry: AL5DGeometry = DEFAULT_GEOMETRY) -> dict:
    """The end-effector pose of one AL5D position (closed form).

    ``position`` is a dictionary with the six AL5D fields (or a RobotPosition).
    Returns a dictionary with the fields of ``EE_FIELDS``.
    """
    v = _as_values(position)
    g = geometry
    heading = g.heading_sign * radians(v["heading"])
    elevation = radians(v["wrist_angle"])  # gripper direction above horizontal
    # height and distance place the wrist axis relative to the shoulder axis
    r = v["distance"] * INCH + g.tool_length_m * cos(elevation)
    z = g.shoulder_height_m + v["height"] * INCH + g.tool_length_m * sin(elevation)
    return {
        "x": r * cos(heading),
        "y": r * sin(heading),
        "z": z,
        "roll": radians(v["wrist_rotation"] - g.roll_zero_deg),
        "pitch": -elevation,
        "yaw": heading,
        "gripper": v["gripper"] / 100.0,
    }


def ee_vector(values, geometry: AL5DGeometry = DEFAULT_GEOMETRY) -> np.ndarray:
    """Vector form of ``ee_pose``: (6,) or (N, 6) in the order of ``FIELDS``
    to (7,) or (N, 7) in the order of ``EE_FIELDS``."""
    arr = np.asarray(values, dtype=float)
    if arr.shape[-1] != len(FIELDS) or arr.ndim not in (1, 2):
        raise ValueError(f"Expected shape (6,) or (N, 6), got {arr.shape}")
    g = geometry
    height, distance, heading, wrist_angle, wrist_rotation, gripper = np.atleast_2d(arr).T
    heading = g.heading_sign * np.radians(heading)
    elevation = np.radians(wrist_angle)
    r = distance * INCH + g.tool_length_m * np.cos(elevation)
    out = np.stack([
        r * np.cos(heading),
        r * np.sin(heading),
        g.shoulder_height_m + height * INCH + g.tool_length_m * np.sin(elevation),
        np.radians(wrist_rotation - g.roll_zero_deg),
        -elevation,
        heading,
        gripper / 100.0,
    ], axis=-1)
    return out[0] if arr.ndim == 1 else out


# ---------------------------------------------------------------------------
# The check by forward kinematics
# ---------------------------------------------------------------------------

def joint_angles(position, geometry: AL5DGeometry = DEFAULT_GEOMETRY) -> dict:
    """Geometric joint angles (degrees) from the AL5D fields.

    The geometric part of ``PositionController.ik_shoulder_elbow_wrist``,
    without the integer rounding and the servo corrections (-20, +25):
    - shoulder: upper arm above horizontal;
    - elbow: the interior angle between upper arm and forearm;
    - wrist: gripper direction relative to the forearm direction.
    """
    v = _as_values(position)
    a, b = geometry.upper_arm_in, geometry.forearm_in
    h, d = v["height"], v["distance"]
    if d <= 0:
        raise ValueError("distance must be positive")
    m = sqrt(h * h + d * d)
    a1 = np.degrees(atan2(h, d))
    a2 = np.degrees(acos((a * a - b * b + m * m) / (2 * a * m)))
    elbow = np.degrees(acos((a * a + b * b - m * m) / (2 * a * b)))
    shoulder = a1 + a2
    forearm_direction = shoulder + elbow - 180.0
    wrist = v["wrist_angle"] - forearm_direction
    return {"base": v["heading"], "shoulder": shoulder, "elbow": elbow,
            "wrist": wrist, "wrist_rotation": v["wrist_rotation"],
            "gripper": v["gripper"]}


def forward_kinematics(angles, geometry: AL5DGeometry = DEFAULT_GEOMETRY) -> dict:
    """End-effector pose from the geometric joint angles of ``joint_angles``,
    by chaining the links in the vertical plane of the arm."""
    g = geometry
    shoulder = radians(angles["shoulder"])
    forearm = shoulder + radians(angles["elbow"]) - np.pi
    tool = forearm + radians(angles["wrist"])
    r = (g.upper_arm_in * INCH * cos(shoulder) + g.forearm_in * INCH * cos(forearm)
         + g.tool_length_m * cos(tool))
    z = (g.shoulder_height_m + g.upper_arm_in * INCH * sin(shoulder)
         + g.forearm_in * INCH * sin(forearm) + g.tool_length_m * sin(tool))
    heading = g.heading_sign * radians(angles["base"])
    return {
        "x": r * cos(heading),
        "y": r * sin(heading),
        "z": z,
        "roll": radians(angles["wrist_rotation"] - g.roll_zero_deg),
        "pitch": -tool,
        "yaw": heading,
        "gripper": angles["gripper"] / 100.0,
    }


def ee_pose_by_fk(position, geometry: AL5DGeometry = DEFAULT_GEOMETRY) -> dict:
    """The same pose as ``ee_pose``, through the joint angles."""
    return forward_kinematics(joint_angles(position, geometry), geometry)


def ee_bounds(pos_min: dict, pos_max: dict, geometry: AL5DGeometry = DEFAULT_GEOMETRY,
              steps: int = 9):
    """The range of each end-effector field over the AL5D position limits
    (``POS_MIN``/``POS_MAX`` of the robot exp/run), by sampling a grid.
    Returns two dictionaries, (low, high). Positions that the arm cannot reach
    are skipped. Use it to normalize the pose to [0, 1]."""
    axes = [np.linspace(pos_min[f], pos_max[f], steps) for f in FIELDS]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(FIELDS))
    a, b = geometry.upper_arm_in, geometry.forearm_in
    reach = np.hypot(grid[:, 0], grid[:, 1])
    grid = grid[(reach < a + b) & (reach > abs(a - b))]
    poses = ee_vector(grid, geometry)
    low, high = poses.min(axis=0), poses.max(axis=0)
    return dict(zip(EE_FIELDS, low)), dict(zip(EE_FIELDS, high))
