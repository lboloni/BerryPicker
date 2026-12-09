"""Contact sheets of the robots of the ProprioTransfer paper.

For each robot: sample frames in different poses, each with its position at
the representation levels of the paper (design/historic/DESIGN-RedesignedPaper-Cluj-2026-12.md):
- L0 motor commands (servo pulses);
- L1 joint angles;
- L2 robot-specific IK parameters;
- L3 end-effector pose.

Reads the packs in ``<demopacks_path>/ProprioTransfer`` directly (yaml, jpg,
mp4); does not import BerryPicker.
"""

import pathlib

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml

from al5d_ee_pose import ee_pose, joint_angles

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

LEVEL_NAMES = {
    "L0": "L0 motor commands",
    "L1": "L1 joint angles",
    "L2": "L2 IK parameters",
    "L3": "L3 end-effector pose",
}

# The robots of the contact sheet: pack (under ProprioTransfer/), the cameras
# shown for each sample, and how the levels are obtained.
ROBOTS = [
    {"robot": "AL5D (real, March 2025)", "pack": "random-both-cameras-video",
     "cameras": ["dev2", "dev3"], "kind": "al5d"},
    {"robot": "AL5D (sim and real, October 2025)", "pack": "al5d-simandreal-random-video",
     "cameras": ["dev039", "devR039"], "kind": "al5d"},
    {"robot": "Franka Panda (DREAM)", "pack": "panda-dream-freeform-shuffled",
     "cameras": ["dev000"], "kind": "joints"},
    {"robot": "Unitree G1, left arm", "pack": "g1-left-arm-freeform",
     "cameras": ["dev000"], "kind": "joints"},
    {"robot": "Inspire hand", "pack": "inspire-hand-freeform-6dof",
     "cameras": ["dev000"], "kind": "joints", "no_l3": True},
    {"robot": "SO-101 (LeRobot, svla_so101_pickplace)", "pack": "so101-svla-pickplace",
     "cameras": ["side", "up"], "kind": "joints", "joint_units": "lerobot"},
    {"robot": "Koch v1.1 (LeRobot, koch_pick_place_5_lego)", "pack": "koch-pickplace-lego",
     "cameras": ["laptop", "phone"], "kind": "joints", "joint_units": "deg"},
    {"robot": "ViperX 300 (static ALOHA, both arms; the left one is used)", "pack": "aloha-static-coffee-left",
     "cameras": ["high", "low"], "kind": "joints"},
    # the UR5 records the end-effector pose (written under joint-position), not joint angles
    {"robot": "UR5 (berkeley_autolab_ur5)", "pack": "ur5-berkeley-autolab",
     "cameras": ["image"], "kind": "pose",
     "pose_units": {"x": "m", "y": "m", "z": "m", "q0": "", "q1": "", "q2": "", "q3": "", "gripper": ""}},
]


def demopacks_path():
    """The demopacks_path of this machine's BerryPicker settings."""
    main = yaml.safe_load(open(pathlib.Path.home() / ".config/BerryPicker/mainsettings.yaml"))
    settings = yaml.safe_load(open(pathlib.Path(main["configpath"]).expanduser()))
    return pathlib.Path(settings["demopacks_path"]).expanduser()


def load_actions(demo_dir):
    return yaml.load(open(pathlib.Path(demo_dir, "_action.yaml")), Loader=yaml.UnsafeLoader)


def load_frame(demo_dir, camera, index):
    """One RGB frame of a demonstration, from a jpg or from the camera video."""
    jpg = pathlib.Path(demo_dir, f"{index:05d}_{camera}.jpg")
    if jpg.exists():
        return cv2.cvtColor(cv2.imread(str(jpg)), cv2.COLOR_BGR2RGB)
    video = pathlib.Path(demo_dir, f"video_{camera}.mp4")
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"cannot read frame {index} of {video}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def choose_samples(pack_dir, n, seed=0):
    """n (demo_dir, frame index) pairs: one demonstration after the other,
    a random frame from each, so the poses differ."""
    rng = np.random.default_rng(seed)
    demos = sorted(d for d in pack_dir.iterdir() if d.is_dir())
    samples = []
    for i in range(n):
        demo = demos[i % len(demos)]
        count = len(load_actions(demo))
        samples.append((demo, int(rng.integers(0, count))))
    return samples


def _fmt(values, unit="", digits=1):
    return "\n".join(f"{k}: {v:.{digits}f}{unit}" for k, v in values.items())


def al5d_levels(action):
    """The four levels of one AL5D action: recorded where the pack has them,
    otherwise computed (marked as such)."""
    pos = action["rc-position-target"]
    levels = {}
    if "rc-pulse-target" in action:
        levels["L0"] = _fmt({f"servo{k}": v for k, v in action["rc-pulse-target"].items()},
                            " us", 0)
    else:
        levels["L0"] = "not recorded"
    if "rc-angle-target" in action:
        levels["L1"] = _fmt({f"servo{k}": v for k, v in action["rc-angle-target"].items()}, "°")
    else:
        a = joint_angles(pos)
        levels["L1"] = "computed (geometric IK):\n" + _fmt(
            {k: a[k] for k in ("base", "shoulder", "elbow", "wrist")}, "°")
    levels["L2"] = "\n".join([
        f"height: {pos['height']:.2f} in", f"distance: {pos['distance']:.2f} in",
        f"heading: {pos['heading']:.1f}°", f"wrist_angle: {pos['wrist_angle']:.1f}°",
        f"wrist_rot: {pos['wrist_rotation']:.1f}°", f"gripper: {pos['gripper']:.0f}"])
    e = ee_pose(pos)
    levels["L3"] = "computed:\n" + "\n".join([
        f"x,y,z: {e['x']*100:.1f}, {e['y']*100:.1f}, {e['z']*100:.1f} cm",
        f"r,p,y: {np.degrees(e['roll']):.0f}, {np.degrees(e['pitch']):.0f}, "
        f"{np.degrees(e['yaw']):.0f}°",
        f"gripper: {e['gripper']:.2f}"])
    return levels


def joint_levels(action, no_l3=False, joint_units="rad"):
    """The levels of a robot recorded as joint positions: in radians (shown in
    degrees), in degrees, or in LeRobot's normalized units (arm joints
    [-100, 100], gripper [0, 100], shown as recorded)."""
    joints = action["joint-position"]
    convert = np.degrees if joint_units == "rad" else (lambda v: v)
    if joint_units == "deg":
        joint_units = "rad"  # shown as degrees, as the converted radians
    short = {k.replace("left_", "").replace("panda_", "").replace("L_", "")
             .replace("_joint", ""): convert(v) for k, v in joints.items()}
    return {
        "L0": "not available",
        "L1": _fmt(short, "°" if joint_units == "rad" else "") +
              ("" if joint_units == "rad" else "\n(LeRobot units)"),
        "L2": "none for this robot",
        "L3": "none (fingers)" if no_l3 else "needs forward\nkinematics (not yet)",
    }


def contact_sheet(robot, root=None, n=6, seed=0, levels=("L0", "L1", "L2", "L3")):
    """One figure for one robot: n sample poses as columns; one row per camera,
    then one text row per representation level."""
    root = root or demopacks_path() / "ProprioTransfer"
    pack_dir = root / robot["pack"]
    samples = choose_samples(pack_dir, n, seed)
    cams = robot["cameras"]
    rows = len(cams) + len(levels)
    heights = [2.4] * len(cams) + [1.1] * len(levels)
    fig, axes = plt.subplots(rows, n, figsize=(1.0 + 2.4 * n, 0.6 + sum(heights)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for col, (demo, idx) in enumerate(samples):
        action = load_actions(demo)[idx]
        if robot["kind"] == "al5d":
            lv = al5d_levels(action)
        elif robot["kind"] == "pose":
            lv = {"L0": "not available", "L1": "not recorded\n(pose only)", "L2": "none for this robot",
                  "L3": _fmt(action["joint-position"], digits=3) + "\n(m; quaternion; gripper)"}
        else:
            lv = joint_levels(action, robot.get("no_l3", False),
                              robot.get("joint_units", "rad"))
        for r, cam in enumerate(cams):
            ax = axes[r, col]
            ax.imshow(load_frame(demo, cam, idx))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{demo.name}\nframe {idx}", fontsize=8)
            if col == 0:
                ax.set_ylabel(cam, rotation=0, ha="right", va="center", fontsize=9)
        for j, level in enumerate(levels):
            ax = axes[len(cams) + j, col]
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.0, 1.0, lv[level], va="top", ha="left", family="monospace",
                    fontsize=7, transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel(LEVEL_NAMES[level].replace(" ", "\n", 1), rotation=0,
                              ha="right", va="center", fontsize=9, weight="bold")
    fig.suptitle(f"{robot['robot']}: pack ProprioTransfer/{robot['pack']}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
