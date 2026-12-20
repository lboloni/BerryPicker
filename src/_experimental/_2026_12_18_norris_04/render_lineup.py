"""render_lineup.py (PLAN-Norris-2026-12-18-Weekend, section 4.4): E2, the line-up of arms rendered in one scene and
one view, so that only the arm differs.

- The models of the MuJoCo Menagerie (~/WORK/robot_models/mujoco_menagerie), the robot file alone (not its scene).
  BerryPicker has no MJCF or URDF of the AL5D: it is skipped (deviation in the progress file).
- The scene: a plain mid-grey floor and back wall, one directional light from the camera's side and MuJoCo's head
  light. The camera at 30 degrees elevation and 45 degrees azimuth, looking at the point half the arm's reach above
  the base, field of view 45 degrees, at the distance where the reach sphere fills 70 % of the frame height; the
  reach is the largest distance of a body from the base over 2,000 random poses. 256 x 256, EGL.
- The motion: 10 demonstrations of 500 steps (seeds 0-9) of an Ornstein-Uhlenbeck process on the joints in
  normalized coordinates u in [-1, 1] (u = -1 and 1 at 5 % inside the joint limits, so the walk stays within 90 % of
  them; joints without limits or wider than 2 pi: +-pi), u <- u - THETA u + SIGMA e, started at 0, clipped. A step
  with a contact between bodies that are not parent and child, a contact with the floor or wall of any body but the
  base, or a body below the floor, is dropped, and the walk goes on until the demonstration has 500 frames (at most
  MAX_STEPS steps): the low arms (UR5e, Koch) touch the floor in most of their joint range.
- The labels are the arm's joint angles (L1, rad); the gripper is fixed open and is not a label.
- The pack as the imports of Norris 03b (write_demo, a level run robot_levels/<arm>_lineup_L1, video), written on
  the local disk and copied to the demopacks.

The variants of B3 (4.4), the base arm with one change of its spec (VARIANTS):
- -colorur5e / -colorpanda: the materials of the arm's visual geoms, ranked by the surface area of their meshes, are
  given the colours of the other arm's materials in the same rank (the largest to the largest);
- -grey: every visual geom one common grey (ARM_GREY, lighter than the scene's), no material;
- -lockj3: joint 3 removed from the model, so its link is fixed at 0 and the arm has 6 moving joints (6 labels);
- -links080 / -links125: the upper arm and the forearm scaled (the positions and meshes of link3 and link4, the
  offset of link5); the base, the shoulder and the hand keep their size. A uniform scale would not show, since the
  camera rule makes every arm fill the same part of the frame.

usage: python render_lineup.py <arm | variant> [--gpu N]"""
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_2026_12_18_norris_03b"))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
import pack_io  # noqa: E402
import sim_import as si  # noqa: E402

MENAGERIE = pathlib.Path.home() / "WORK/robot_models/mujoco_menagerie"
ARMS = {"panda": "franka_emika_panda/panda.xml", "fr3": "franka_fr3/fr3.xml",
        "ur5e": "universal_robots_ur5e/ur5e.xml", "xarm7": "ufactory_xarm7/xarm7.xml",
        "lite6": "ufactory_lite6/lite6.xml", "iiwa": "kuka_iiwa_14/iiwa14.xml", "gen3": "kinova_gen3/gen3.xml",
        "sawyer": "rethink_robotics_sawyer/sawyer.xml", "so101": "robotstudio_so101/so101.xml",
        "koch": "low_cost_robot_arm/low_cost_robot_arm.xml", "vx300s": "trossen_vx300s/vx300s.xml"}
# the axis sequences, written by hand as in deviation 7 of Norris 03 (the standard ones of the arms)
AXES = {"panda": "YPRPRPR", "fr3": "YPRPRPR", "ur5e": "YPPPYR", "xarm7": "YPRPRPR", "lite6": "YPPRPR",
        "iiwa": "YPRPRPR", "gen3": "YPRPRPR", "sawyer": "YPRPRPR", "so101": "YPPPR", "koch": "YPPPR",
        "vx300s": "YPPRPR"}
NAMES = {"panda": "Franka Panda", "fr3": "Franka FR3", "ur5e": "UR5e", "xarm7": "UFactory xArm 7",
         "lite6": "UFactory Lite 6", "iiwa": "KUKA iiwa 14", "gen3": "Kinova Gen3", "sawyer": "Rethink Sawyer",
         "so101": "SO-101", "koch": "Koch v1.1", "vx300s": "ViperX 300 S"}
GRIPPER = ("finger", "driver", "knuckle", "gripper")
DEMOS, STEPS, THETA, SIGMA, MAX_STEPS = 10, 500, 0.02, 0.06, 10000
SIZE, FOVY, FILL, ELEVATION, AZIMUTH = 256, 45.0, 0.7, 30.0, 45.0
GREY = [0.5, 0.5, 0.5, 1]
ARM_GREY = [0.7, 0.7, 0.7, 1]


def arm_joints(m):
    return [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
            and not any(g in m.joint(i).name for g in GRIPPER)]


def open_gripper(m, d, arm):
    for i in range(m.njnt):
        if any(g in m.joint(i).name for g in GRIPPER):
            lo, hi = m.jnt_range[i]
            d.qpos[m.jnt_qposadr[i]] = 0.0 if arm == "xarm7" else (hi if abs(hi) >= abs(lo) else lo)


def limits(m, joints):
    lo, hi = [], []
    for j in joints:
        a, b = m.jnt_range[j]
        if not m.jnt_limited[j] or b - a > 2 * np.pi:
            a, b = -np.pi, np.pi
        lo.append(a)
        hi.append(b)
    return np.array(lo), np.array(hi)


def to_q(u, lo, hi):
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
    return mid + half * u


def reach(m, joints, lo, hi, n=2000, seed=0):
    d = mujoco.MjData(m)
    rng, r = np.random.default_rng(seed), 0.0
    for _ in range(n):
        d.qpos[[m.jnt_qposadr[j] for j in joints]] = to_q(rng.uniform(-1, 1, len(joints)), lo, hi)
        mujoco.mj_kinematics(m, d)
        r = max(r, float(np.linalg.norm(d.xpos[1:], axis=1).max()))
    return r


def camera_pose(r):
    target = np.array([0, 0, r / 2])
    dist = r / np.sin(np.arctan(FILL * np.tan(np.radians(FOVY) / 2)))
    el, az = np.radians(ELEVATION), np.radians(AZIMUTH)
    h = np.array([np.cos(az), np.sin(az), 0])
    pos = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    f = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(f, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return pos, np.concatenate([right, up]), h


def model(arm, spec_edit=None):
    """the arm in the scene; spec_edit(spec) changes the spec first (the variants of B3)"""
    spec = mujoco.MjSpec.from_file(str(MENAGERIE / ARMS[arm]))
    if spec_edit:
        spec_edit(spec)
    m0 = spec.compile()
    joints = arm_joints(m0)
    lo, hi = limits(m0, joints)
    r = reach(m0, joints, lo, hi)
    pos, xyaxes, h = camera_pose(r)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10 * r, 10 * r, 0.1], rgba=GREY)
    wall = -1.5 * r * h
    zaxis = h                                            # the wall faces the camera
    axis = np.cross([0, 0, 1], zaxis)
    quat = np.concatenate([[np.cos(np.pi / 4)], np.sin(np.pi / 4) * axis / np.linalg.norm(axis)])
    spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10 * r, 10 * r, 0.1], rgba=GREY,
                            pos=[wall[0], wall[1], 0], quat=quat)
    spec.worldbody.add_light(name="key", pos=pos + [0, 0, r], dir=-(pos + [0, 0, r]) / np.linalg.norm(pos + [0, 0, r]),
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6])
    spec.worldbody.add_camera(name="lineup", pos=pos, fovy=FOVY)
    cam = spec.camera("lineup")
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = xyaxes
    m = spec.compile()
    return m, joints, lo, hi, r


def materials_by_use(spec):
    """the materials of the visual geoms (contype 0), by the surface area of their meshes, largest first"""
    m = spec.copy().compile()
    area = {}
    for g in range(m.ngeom):
        mat, mesh = m.geom_matid[g], m.geom_dataid[g]
        if mat < 0 or m.geom_contype[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        f = m.mesh_face[m.mesh_faceadr[mesh]:m.mesh_faceadr[mesh] + m.mesh_facenum[mesh]]
        a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
        name = m.material(mat).name
        area[name] = area.get(name, 0.0) + float(a)
    return sorted(area, key=area.get, reverse=True)


def colours_of(other):
    def edit(spec):
        o = mujoco.MjSpec.from_file(str(MENAGERIE / ARMS[other]))
        theirs = [list(o.material(n).rgba) for n in materials_by_use(o)]
        for i, n in enumerate(materials_by_use(spec)):
            mat = spec.material(n)
            mat.rgba = theirs[i % len(theirs)]
    return edit


def all_grey(spec):
    for g in spec.geoms:
        if g.contype == 0:
            g.material, g.rgba = "", ARM_GREY


def lock(joint):
    def edit(spec):
        for a in [a for a in spec.actuators if a.target == joint]:
            spec.delete(a)
        for k in list(spec.keys):                    # the keyframes have one qpos entry per joint
            spec.delete(k)
        spec.delete(spec.joint(joint))
    return edit


def links(factor, bodies=("link3", "link4"), offsets=("link3", "link4", "link5")):
    def edit(spec):
        for b in offsets:
            spec.body(b).pos = np.array(spec.body(b).pos) * factor
        meshes = {g.meshname for b in bodies for g in spec.body(b).geoms if g.meshname}
        for g in (g for b in bodies for g in spec.body(b).geoms):
            g.pos = np.array(g.pos) * factor
        for n in meshes:
            spec.mesh(n).scale = np.array(spec.mesh(n).scale) * factor
    return edit


VARIANTS = {"panda-lineup-colorur5e": ("panda", colours_of("ur5e")), "ur5e-lineup-colorpanda": ("ur5e", colours_of("panda")),
            "panda-lineup-grey": ("panda", all_grey), "xarm7-lineup-grey": ("xarm7", all_grey),
            "iiwa-lineup-grey": ("iiwa", all_grey), "panda-lineup-lockj3": ("panda", lock("joint3")),
            "panda-lineup-links080": ("panda", links(0.8)), "panda-lineup-links125": ("panda", links(1.25))}


def collides(m, d):
    if (d.xpos[1:, 2] < -1e-3).any():
        return True
    floor_walls = {m.geom("floor").id, m.geom("wall").id}
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.geom1 in floor_walls or c.geom2 in floor_walls:
            body = b2 if c.geom1 in floor_walls else b1
            if m.body_parentid[body] != 0:
                return True
            continue
        if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
            continue
        return True
    return False


def walk(n_joints, seed, steps=STEPS):
    return np.array([u for _, u in zip(range(steps), walker(n_joints, seed))])


def walker(n_joints, seed):
    rng, u = np.random.default_rng(seed), np.zeros(n_joints)
    while True:
        u = np.clip(u - THETA * u + SIGMA * rng.standard_normal(n_joints), -1, 1)
        yield u.copy()


def render(arm, config_name=None, pack_name=None, spec_edit=None, note=""):
    config_name = config_name or f"{arm}-lineup"
    pack_name = pack_name or f"lineup-{config_name.removesuffix('-lineup').replace('-lineup-', '-')}"
    m, joints, lo, hi, r = model(arm, spec_edit)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, SIZE, SIZE)
    partial = si.local(pack_name)
    total, dropped = 0, 0
    for seed in range(DEMOS):
        mujoco.mj_resetData(m, d)
        open_gripper(m, d, arm)
        frames, qs, steps = [], [], []
        for k, u in enumerate(walker(len(joints), seed)):
            if len(frames) == STEPS or k == MAX_STEPS:
                break
            q = to_q(u, lo, hi)
            d.qpos[[m.jnt_qposadr[j] for j in joints]] = q
            mujoco.mj_forward(m, d)
            if collides(m, d):
                dropped += 1
                continue
            renderer.update_scene(d, camera="lineup")
            frames.append(renderer.render().copy())
            qs.append(q)
            steps.append(k)
        total += si.write_demo(partial / f"episode_{seed:03d}", frames, np.array(qs), None, None, steps,
                               {"lineup_seed": seed})
        print(config_name, seed, len(frames), "frames", flush=True)
    run = config_name.replace("-", "_")
    pack_io.finish(pack_name, run, partial, {
        "renderer": "MuJoCo " + mujoco.__version__ + ", EGL", "model": f"MuJoCo Menagerie {ARMS[arm]}",
        "scene": {"floor_wall_rgba": GREY, "elevation_deg": ELEVATION, "azimuth_deg": AZIMUTH, "fovy_deg": FOVY,
                  "reach_m": round(r, 4), "fill_of_frame_height": FILL},
        "motion": {"demos": DEMOS, "frames_per_demo": STEPS, "max_steps": MAX_STEPS, "theta": THETA, "sigma": SIGMA,
                   "within": "90 % of the joint limits",
                   "dropped_for_contacts": dropped},
        "joints": [m.joint(j).name for j in joints], "note": note,
        }, total, len(joints), f"the joint angles of the rendered {NAMES[arm]} (rad)",
        f"# {NAMES[arm]}, {config_name}: E2 of PLAN-Norris-2026-12-18-Weekend (section 4.4), rendered.\n",
        "src/_experimental/_2026_12_18_norris_04/render_lineup.py")
    return {"configuration": config_name, "pack": pack_name, "frames": total, "dropped": dropped}


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = sys.argv[sys.argv.index("--gpu") + 1]
    if sys.argv[1] in VARIANTS:
        arm, edit = VARIANTS[sys.argv[1]]
        print(render(arm, sys.argv[1], spec_edit=edit, note=f"variant of B3: {sys.argv[1]}"))
    else:
        print(render(sys.argv[1]))
