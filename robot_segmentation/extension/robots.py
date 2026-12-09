"""PLAN-ExtendedSegmentedImage steps 2-4: the robot models (MuJoCo Menagerie), the mapping from
the labels of the packs to the model joints, and the rendering of the robot silhouette and
colors through a camera that can be fitted (position, look-at point, roll, field of view, and
the aspect ratio of the frames before they were resized to 256 x 256)."""
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "consistency"))
from common import CONFIGS, DEMOPACKS  # noqa: E402

MENAGERIE = pathlib.Path.home() / "WORK/robot_models/mujoco_menagerie"

# config: model, {label: model joint}, unit, the body whose subtree is rendered (None: all),
# fixed joints (name: value), calibrate (fit a per-joint offset).
# Optional, the joint mapping found by mapping_search.py (MAPPING-Fixes.md): signs (+1/-1 per joint,
# the label's direction against the model's axis) and zero_deg (a fixed offset per joint, degrees).
# Without them a joint is mapped as before (sign +1, offset 0): deleting them reverts the fix.
# Optional: aspect (the recorded width / height of the camera, from the dataset's meta/info.json;
# without it the fit picks one of 1, 4/3, 16/9) and offset_limit_deg (the bound on the fitted offsets).
ROBOTS = {
    "panda": dict(xml="franka_emika_panda/panda.xml",
                  joints={f"panda_joint{i}": f"joint{i}" for i in range(1, 8)}, unit="rad",
                  subtree=None, fixed={"finger_joint1": 0.02, "finger_joint2": 0.02}, calibrate=False),
    "aloha-high": dict(xml="trossen_vx300s/vx300s.xml",
                       joints={"left_waist": "waist", "left_shoulder": "shoulder", "left_elbow": "elbow",
                               "left_forearm_roll": "forearm_roll", "left_wrist_angle": "wrist_angle",
                               "left_wrist_rotate": "wrist_rotate"}, unit="rad",
                       subtree=None, fixed={"left_finger": 0.04, "right_finger": -0.04}, calibrate=False,
                       aspect=4 / 3),   # fix of 2026-12-08 (MAPPING-Fixes.md); the joint mapping was verified as right
    "g1": dict(xml="unitree_g1/g1.xml",
               joints={j: j for j in ["left_shoulder_pitch_joint", "left_shoulder_roll_joint",
                                      "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
                                      "left_wrist_pitch_joint", "left_wrist_yaw_joint"]}, unit="rad",
               subtree="left_shoulder_pitch_link", fixed={}, calibrate=False),
    "so101-side": dict(xml="robotstudio_so101/so101.xml",
                       joints={j: j for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                              "wrist_roll", "gripper"]}, unit="lerobot",
                       subtree=None, fixed={}, calibrate=True),
    "koch-laptop": dict(xml="low_cost_robot_arm/low_cost_robot_arm.xml",
                        joints={"shoulder_pan": "base_rotation", "shoulder_lift": "pitch", "elbow_flex": "elbow",
                                "wrist_flex": "wrist_pitch", "wrist_roll": "wrist_roll", "gripper": "gripper"},
                        unit="deg", subtree=None, fixed={},
                        # fix of 2026-12-08 (MAPPING-Fixes.md); to revert: calibrate=True and delete the
                        # signs, zero_deg and aspect entries (v1: no signs, free offsets, aspect fitted)
                        calibrate=False, signs=[-1, 1, -1, -1, 1, 1], zero_deg=[0, 0, 0, 0, 0, 0], aspect=4 / 3),
}


def labels(config, episode):
    pack = CONFIGS[config][0]
    acts = yaml.load(open(DEMOPACKS / pack / episode / "_action.yaml"), Loader=yaml.UnsafeLoader)
    return [a["joint-position"] for a in acts]


class Robot:
    """one model with one fitted camera; render() gives the silhouette (and colors)"""

    def __init__(self, config, mapping=None):
        """mapping: entries that replace those of ROBOTS[config] (joints, signs, zero_deg, ...)"""
        self.config, self.r = config, {**ROBOTS[config], **(mapping or {})}
        spec = mujoco.MjSpec.from_file(str(MENAGERIE / self.r["xml"]))
        spec.worldbody.add_camera(name="fit", pos=[2, 0, 1], quat=[1, 0, 0, 0], fovy=45)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 2048, 2048   # the wide canvas
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.cam = self.m.camera("fit").id
        self.jids = [self.m.joint(j).id for j in self.r["joints"].values()]
        self.qadr = [self.m.jnt_qposadr[j] for j in self.jids]
        self.lo, self.hi = self.m.jnt_range[self.jids, 0], self.m.jnt_range[self.jids, 1]
        self.geoms = self._geoms()
        self.renderers = {}
        mujoco.mj_resetData(self.m, self.d)
        self.home = self.d.qpos.copy()
        if self.m.nq > 7 and self.m.joint(0).type == mujoco.mjtJoint.mjJNT_FREE:
            self.home[2] = 0.8   # the G1 standing; its pose does not matter, the camera moves with it
        for name, v in self.r["fixed"].items():
            self.home[self.m.jnt_qposadr[self.m.joint(name).id]] = v

    def _geoms(self):
        if self.r["subtree"] is None:
            bodies = set(range(1, self.m.nbody))
        else:
            root = self.m.body(self.r["subtree"]).id
            bodies = {b for b in range(self.m.nbody) if self._ancestor(b, root)}
        return np.array([g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in bodies
                         and self.m.geom_rgba[g, 3] > 0 and self.m.geom_group[g] < 3])

    def _ancestor(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def angles(self, label, offsets=None):
        """the model joint angles of one label dict"""
        v = np.array([label[k] for k in self.r["joints"]], float)
        unit = self.r["unit"]
        if unit == "deg":
            q = np.radians(v)
        elif unit == "lerobot":   # [-100, 100] (the gripper [0, 100]) onto the model's joint range
            q = self.lo + (v + 100) / 200 * (self.hi - self.lo)
            q[-1] = self.lo[-1] + v[-1] / 100 * (self.hi[-1] - self.lo[-1])
        else:
            q = v
        q = q * np.array(self.r.get("signs", [1] * len(q))) + np.radians(self.r.get("zero_deg", [0] * len(q)))
        if offsets is not None:
            q = q + offsets
        return q

    def set_pose(self, q):
        self.d.qpos[:] = self.home
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)   # the camera poses (mj_kinematics does not update them)

    def set_camera(self, p):
        """p: look-at x, y, z; azimuth, elevation (deg); distance; roll (deg); fovy (deg)"""
        tx, ty, tz, az, el, dist, roll, fovy = p[:8]
        a, e = np.radians(az), np.radians(el)
        back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # camera -> +z axis
        pos = np.array([tx, ty, tz]) + dist * back
        z = back / np.linalg.norm(back)
        x = np.cross([0, 0, 1], z)
        x = x / (np.linalg.norm(x) + 1e-9)
        y = np.cross(z, x)
        r = np.radians(roll)
        x, y = np.cos(r) * x + np.sin(r) * y, -np.sin(r) * x + np.cos(r) * y
        mat = np.stack([x, y, z], 1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, mat.ravel())
        self.m.cam_pos[self.cam], self.m.cam_quat[self.cam], self.m.cam_fovy[self.cam] = pos, quat, fovy
        mujoco.mj_camlight(self.m, self.d)

    def renderer(self, w, h):
        if (w, h) not in self.renderers:
            self.renderers[(w, h)] = mujoco.Renderer(self.m, h, w)
        return self.renderers[(w, h)]

    def silhouette(self, size, aspect, wide=False):
        """the robot mask (size x size), rendered at the frames' original aspect and resized as
        the packs were; wide: the field of view of the extended canvas (twice the frame)"""
        h = size
        w = int(round(size * aspect))
        fovy = self.m.cam_fovy[self.cam]
        if wide:
            self.m.cam_fovy[self.cam] = np.degrees(2 * np.arctan(2 * np.tan(np.radians(fovy) / 2)))
        r = self.renderer(w, h)
        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=self.cam)
        seg = r.render()
        r.disable_segmentation_rendering()
        self.m.cam_fovy[self.cam] = fovy
        mask = np.isin(seg[:, :, 0], self.geoms) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        return cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)

    def colors(self, size, aspect, wide=False):
        """the RGB rendering (size x size) and the geom id of each pixel (-1: not the robot)"""
        h, w = size, int(round(size * aspect))
        fovy = self.m.cam_fovy[self.cam]
        if wide:
            self.m.cam_fovy[self.cam] = np.degrees(2 * np.arctan(2 * np.tan(np.radians(fovy) / 2)))
        r = self.renderer(w, h)
        r.update_scene(self.d, camera=self.cam)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=self.cam)
        seg = r.render()
        r.disable_segmentation_rendering()
        self.m.cam_fovy[self.cam] = fovy
        ids = np.where(np.isin(seg[:, :, 0], self.geoms) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        ids = cv2.resize(ids.astype(np.int32), (size, size), interpolation=cv2.INTER_NEAREST)
        return rgb, ids

    def center(self, qs):
        """the mean position of the robot's bodies over some poses: the first look-at point"""
        pts = []
        for q in qs:
            self.set_pose(q)
            pts.append(self.d.xpos[np.unique(self.m.geom_bodyid[self.geoms])].mean(0))
        return np.mean(pts, 0), np.ptp(np.concatenate([self.d.xpos[np.unique(self.m.geom_bodyid[self.geoms])]]), 0).max()
