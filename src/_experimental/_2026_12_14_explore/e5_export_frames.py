"""Step E5, the RoboPose check, part 1 (BerryPicker venv, MuJoCo).

For so101-side and g1: converts the MuJoCo Menagerie model (the bodies and geoms that
robot_segmentation/extension/robots.py renders: Robot.geoms, the subtree of ROBOTS[config])
to a URDF with OBJ meshes, and writes for 5 held-out test frames everything RoboPose's
renderer needs: the model joint angles of the label (Robot.angles, with the fitted offsets
when calibrate=True), the fitted camera (camera.yaml) as K and the camera pose TWC
(OpenCV convention, z forward), the fixed offline mask resized to 128 x 128, and the IoU of
MuJoCo's own rendering with that mask (the reference).
The frames are those of the held-out IoU of fit_camera.py (frames_for(config, test, 32,
seed=2), size 128): the first 5.
Writes <ext>/runs/robopose_e5/<config>/{robot.urdf, meshes/*.obj, frames.npz}.
"""
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")   # before mujoco, as robots.py does
import cv2
import mujoco
import numpy as np
import yaml

BP = pathlib.Path("/home/robert/WORK/GitHub/BerryPicker")
sys.path.insert(0, str(BP / "robot_segmentation" / "extension"))
sys.path.insert(0, str(BP / "robot_segmentation" / "consistency"))
from robots import Robot  # noqa: E402
from fit_camera import frames_for  # noqa: E402
from common import WORK, episodes, split  # noqa: E402

OUT = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/runs/robopose_e5")
SIZE, N = 128, 5


def quat_to_rpy(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    return rot_to_rpy(R)


def rot_to_rpy(R):
    # URDF rpy: R = Rz(y) Ry(p) Rx(r)
    p = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(R[2, 0]) > 1 - 1e-9:   # gimbal lock (pitch +-90 deg): roll set to 0, all in yaw
        return 0.0, p, np.arctan2(-R[0, 1], R[1, 1])
    r = np.arctan2(R[2, 1], R[2, 2])
    y = np.arctan2(R[1, 0], R[0, 0])
    return r, p, y


def origin(pos, rpy):
    return f'<origin xyz="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" rpy="{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"/>'


def write_urdf(rob, out):
    m = rob.m
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    gset = set(rob.geoms.tolist())
    bodies = sorted({b for b in range(1, m.nbody) if any(m.geom_bodyid[g] == b for g in gset)} |
                    {b for b in range(1, m.nbody) if rob.r["subtree"] is None or rob._ancestor(b, m.body(rob.r["subtree"]).id)})
    root = min(bodies)
    links, joints = [], []
    for b in bodies:
        vis = []
        for g in [g for g in rob.geoms if m.geom_bodyid[g] == b]:
            o = origin(m.geom_pos[g], quat_to_rpy(m.geom_quat[g]))
            t, s = int(m.geom_type[g]), m.geom_size[g]
            if t == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
                name = f"g{g}.obj"
                with open(out / "meshes" / name, "w") as fo:   # plain OBJ (vertices, triangles)
                    fo.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
                    fo.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
                vis.append(f'<visual>{o}<geometry><mesh filename="meshes/{name}"/></geometry></visual>')
            elif t == int(mujoco.mjtGeom.mjGEOM_BOX):
                vis.append(f'<visual>{o}<geometry><box size="{2*s[0]} {2*s[1]} {2*s[2]}"/></geometry></visual>')
            elif t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                vis.append(f'<visual>{o}<geometry><sphere radius="{s[0]}"/></geometry></visual>')
            elif t in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                vis.append(f'<visual>{o}<geometry><cylinder radius="{s[0]}" length="{2*s[1]}"/></geometry></visual>')
                if t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):   # the two caps
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, m.geom_quat[g])
                    ax = R.reshape(3, 3)[:, 2]
                    for sgn in (1, -1):
                        vis.append(f'<visual>{origin(m.geom_pos[g] + sgn * s[1] * ax, (0, 0, 0))}'
                                   f'<geometry><sphere radius="{s[0]}"/></geometry></visual>')
            else:
                raise ValueError(f"geom type {t}")
        links.append(f'<link name="{m.body(b).name}">{"".join(vis)}'
                     '<inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>')
        if b == root:
            continue
        parent = m.body_parentid[b]
        jids = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        assert len(jids) <= 1, (m.body(b).name, jids)
        pos, rpy = m.body_pos[b], quat_to_rpy(m.body_quat[b])
        if jids and m.jnt_type[jids[0]] == int(mujoco.mjtJoint.mjJNT_HINGE):
            j = jids[0]
            assert np.allclose(m.jnt_pos[j], 0, atol=1e-6), (m.joint(j).name, m.jnt_pos[j])
            lim = m.jnt_range[j]
            joints.append(f'<joint name="{m.joint(j).name}" type="revolute">{origin(pos, rpy)}'
                          f'<parent link="{m.body(parent).name}"/><child link="{m.body(b).name}"/>'
                          f'<axis xyz="{m.jnt_axis[j][0]} {m.jnt_axis[j][1]} {m.jnt_axis[j][2]}"/>'
                          f'<limit lower="{lim[0]}" upper="{lim[1]}" effort="10" velocity="10"/></joint>')
        else:
            assert not jids, (m.body(b).name, m.jnt_type[jids[0]])
            joints.append(f'<joint name="fixed_{m.body(b).name}" type="fixed">{origin(pos, rpy)}'
                          f'<parent link="{m.body(parent).name}"/><child link="{m.body(b).name}"/></joint>')
    # the root's parent frame as the URDF base, so that the root's own joint (if any) is kept
    rp = m.body_parentid[root]
    jr = [j for j in range(m.njnt) if m.jnt_bodyid[j] == root and m.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_HINGE)]
    base = "urdf_base"
    links.insert(0, f'<link name="{base}"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>')
    pos, rpy = m.body_pos[root], quat_to_rpy(m.body_quat[root])
    if jr:
        j = jr[0]
        lim = m.jnt_range[j]
        joints.append(f'<joint name="{m.joint(j).name}" type="revolute">{origin(pos, rpy)}<parent link="{base}"/>'
                      f'<child link="{m.body(root).name}"/><axis xyz="{m.jnt_axis[j][0]} {m.jnt_axis[j][1]} {m.jnt_axis[j][2]}"/>'
                      f'<limit lower="{lim[0]}" upper="{lim[1]}" effort="10" velocity="10"/></joint>')
    else:
        joints.append(f'<joint name="fixed_root" type="fixed">{origin(pos, rpy)}<parent link="{base}"/>'
                      f'<child link="{m.body(root).name}"/></joint>')
    (out / "robot.urdf").write_text(f'<?xml version="1.0"?>\n<robot name="{rob.config}">\n' +
                                    "\n".join(links + joints) + "\n</robot>\n")
    return rp


def main():
    for config in ["so101-side", "g1"]:
        out = OUT / config
        rob = Robot(config)
        cam = yaml.safe_load(open(WORK / "extension" / config / "camera.yaml"))
        p, aspect = np.array(cam["camera"], float), float(cam["aspect"])
        off = np.array(cam["offsets"], float) if rob.r["calibrate"] else None
        base_parent = write_urdf(rob, out)
        s = split(config)
        test = s["test"] if s else episodes(config)[len(episodes(config)) * 2 // 3:]
        data = frames_for(config, test, 32, 2)[:N]
        rob.set_camera(p)
        h, w = SIZE, int(round(SIZE * aspect))
        fovy = rob.m.cam_fovy[rob.cam]
        fy = (h / 2) / np.tan(np.radians(fovy) / 2)
        K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
        rec = dict(K=K, h=h, w=w, size=SIZE, aspect=aspect, joint_names=np.array(list(rob.r["joints"].values())))
        qs, masks, ious, TWCs, TWOs = [], [], [], [], []
        for lab, mask in data:
            q = rob.angles(lab, off)
            rob.set_pose(q)
            rob.set_camera(p)
            R = rob.d.cam_xmat[rob.cam].reshape(3, 3)
            TWC = np.eye(4)
            TWC[:3, :3] = R @ np.diag([1, -1, -1])   # MuJoCo camera (y up, looks along -z) -> OpenCV
            TWC[:3, 3] = rob.d.cam_xpos[rob.cam]
            TWO = np.eye(4)
            TWO[:3, :3] = rob.d.xmat[base_parent].reshape(3, 3)
            TWO[:3, 3] = rob.d.xpos[base_parent]
            t = cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=0).astype(bool)
            sil = rob.silhouette(SIZE, aspect)
            qs.append(q); masks.append(t); TWCs.append(TWC); TWOs.append(TWO)
            ious.append((sil & t).sum() / max((sil | t).sum(), 1))
        np.savez(out / "frames.npz", q=np.array(qs), mask=np.array(masks), TWC=np.array(TWCs), TWO=np.array(TWOs),
                 iou_mujoco=np.array(ious), **rec)
        print(config, "test episodes", len(test), "MuJoCo IoU per frame", np.round(ious, 3), "fovy", fovy, "aspect", aspect)


if __name__ == "__main__":
    main()
