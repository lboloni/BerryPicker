"""check_fk.py (PLAN-Norris-2026-12-17, phase 2 step 4; X1.6 of PLAN-ImportingOXE.md): the check of the joint
labels of an imported configuration with the forward kinematics of its MuJoCo Menagerie model.

- 500 equally spaced frames of the pack; the model posed with the joint labels (the first n hinge joints of
  the model, in order); the position of the last link.
- With a recorded end-effector position: a similarity transform (Umeyama) from the computed to the recorded
  positions, together with a fixed tool offset in the frame of the last link (the recorded point is the
  tool point, not the link; alternating least squares, 30 rounds; deviation 5). Reported: the RMS residual
  in cm and the correlation per axis. Passes: residual below 3 cm (6 cm for the UR5 configurations, whose
  model is the UR5e) and every correlation above 0.95.
- Without one: the share of frames with a joint outside the model's limits (0.01 rad tolerance); passes at
  most 1 %. The Cobotta has no Menagerie model: the limits of its data sheet.
- A failed check tries the orders of the joints that keep the base first (at most 120) and reports the
  best; it never applies one: that is a question for a person.
Writes <out>/datasets/fk_check.csv (one row per configuration, replaced on a rerun) and fk_<config>.png.

usage: python check_fk.py <configuration> [...]"""
import csv
import itertools
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42
MENAGERIE = pathlib.Path.home() / "WORK/robot_models/mujoco_menagerie"
DEMOPACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
OUT = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/norris_03/datasets"
N, TOL, MAX_ORDERS = 500, 0.01, 120
COBOTTA_DEG = [(-150, 150), (-60, 100), (-70, 140), (-170, 170), (-90, 135), (-170, 170)]
# configuration: (model, last link, pack, joints key, end-effector key and fields or None, threshold cm)
CHECKS = {
    "ur5": ("universal_robots_ur5e/ur5e.xml", "wrist_3_link", "ur5-berkeley-autolab-j", "ur5-joints",
            ("joint-position", ["x", "y", "z"]), 6),
    "ur5-asu": ("universal_robots_ur5e/ur5e.xml", "wrist_3_link", "oxe-asu-table-top", "joint-position", None, 6),
    "franka-toto": ("franka_emika_panda/panda.xml", "hand", "oxe-toto", "joint-position", None, 3),
    "franka-taco": ("franka_emika_panda/panda.xml", "hand", "oxe-taco-play", "joint-position",
                    ("ee-pose", ["x", "y", "z"]), 3),
    "xarm7-ucsd": ("ufactory_xarm7/xarm7.xml", "link7", "oxe-ucsd-kitchen", "joint-position", None, 3),
    "iiwa-stanford": ("kuka_iiwa_14/iiwa14.xml", "link7", "oxe-stanford-kuka", "joint-position",
                      ("ee-pose", ["x", "y", "z"]), 3),
    "cobotta-lsmo": (None, None, "oxe-tokyo-u-lsmo", "joint-position", None, 3),
}


def labels(pack, key, ee):
    """[frames, joints], [frames, 3] or None, the demonstration of each frame"""
    q, p, demo = [], [], []
    for d in sorted(x for x in (DEMOPACKS / pack).iterdir() if x.is_dir()):
        for a in yaml.safe_load(open(d / "_action.yaml")):
            q.append(list(a[key].values()))
            if ee:
                p.append([a[ee[0]][f] for f in ee[1]])
            demo.append(d.name)
    return np.asarray(q), (np.asarray(p) if ee else None), np.asarray(demo)


def forward(model, link, q):
    m = mujoco.MjModel.from_xml_path(str(MENAGERIE / model))
    d = mujoco.MjData(m)
    hinges = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE][:q.shape[1]]
    addr = [m.jnt_qposadr[i] for i in hinges]
    body = m.body(link).id
    xs, rs = [], []
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[addr] = row
        mujoco.mj_kinematics(m, d)
        xs.append(d.xpos[body].copy())
        rs.append(d.xmat[body].reshape(3, 3).copy())
    ranges = m.jnt_range[hinges]
    return np.asarray(xs), np.asarray(rs), ranges


def umeyama(x, y):
    """s, R, c with y ~ s R x + c"""
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ sign @ vt
    s = np.trace(np.diag(d) @ sign) / xc.var(0).sum()
    return s, r, my - s * r @ mx


def fit(x, rot, p):
    """the similarity transform and the tool offset t: p ~ s R (x + rot t) + c; returns (fitted, residual cm)"""
    t = np.zeros(3)
    for _ in range(30):
        y = x + rot @ t
        s, r, c = umeyama(y, p)
        target = ((p - c) @ r) / s - x                       # = rot t, per frame
        t = np.linalg.lstsq(rot.reshape(-1, 3), target.reshape(-1), rcond=None)[0]
    fitted = s * (x + rot @ t) @ r.T + c
    return fitted, 100 * np.sqrt(((fitted - p) ** 2).sum(1).mean()), t


def outside(q, ranges):
    return float(((q < ranges[:, 0] - TOL) | (q > ranges[:, 1] + TOL)).any(1).mean())


def check(config):
    model, link, pack, key, ee, threshold = CHECKS[config]
    q, p, demo = labels(pack, key, ee)
    pick = np.linspace(0, len(q) - 1, min(N, len(q))).astype(int)
    row = {"configuration": config, "model": model or "data sheet", "frames": len(q), "test": "", "residual_cm": "",
           "corr_min": "", "outside_limits": "", "tool_offset_m": "", "best_order": "", "passes": False}
    if model is None:
        ranges = np.radians(np.asarray(COBOTTA_DEG, dtype=float))
        row.update(test="limits", outside_limits=round(outside(q[pick], ranges), 4))
        row["passes"] = row["outside_limits"] <= 0.01
        return row, None
    x, rot, ranges = forward(model, link, q[pick])
    row["outside_limits"] = round(outside(q[pick], ranges), 4)
    if p is None:
        row.update(test="limits")
        row["passes"] = row["outside_limits"] <= 0.01
        if not row["passes"]:
            row["best_order"] = best_order(q[pick], lambda qq: outside(qq, ranges))
        return row, None
    fitted, residual, t = fit(x, rot, p[pick])
    corr = min(np.corrcoef(fitted[:, i], p[pick][:, i])[0, 1] for i in range(3))
    row.update(test="ee", residual_cm=round(residual, 2), corr_min=round(float(corr), 4),
               tool_offset_m=" ".join(f"{v:.3f}" for v in t))
    row["passes"] = residual < threshold and corr > 0.95
    if not row["passes"]:
        row["best_order"] = best_order(q[pick], lambda qq: fit(*forward(model, link, qq)[:2], p[pick])[1])
    plot(config, q, p, demo, model, link, threshold, row)
    return row, None


def best_order(q, score):
    """the order of the joints (base first) with the best score, among at most MAX_ORDERS"""
    n = q.shape[1]
    orders = itertools.islice(itertools.permutations(range(1, n)), MAX_ORDERS)
    best = min(((score(q[:, [0, *o]]), (0, *o)) for o in orders), key=lambda x: x[0])
    return f"{list(best[1])} score {best[0]:.4f}"


def plot(config, q, p, demo, model, link, threshold, row):
    """the computed (fitted) and the recorded end-effector position over 3 demonstrations"""
    demos = list(dict.fromkeys(demo))[:3]
    mask = np.isin(demo, demos)
    x, rot, _ = forward(model, link, q[mask])
    s_fit, residual, t = fit(x, rot, p[mask])
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, "xyz")):
        ax.plot(p[mask][:, i], lw=1.2, label="recorded")
        ax.plot(s_fit[:, i], lw=1, ls="--", label="from the joints")
        ax.set_ylabel(f"{name} (m)")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"{config}: residual {row['residual_cm']} cm over 500 frames (pass below {threshold} cm)",
                      fontsize=9)
    axes[-1].set_xlabel("frame (3 demonstrations)")
    fig.tight_layout()
    fig.savefig(OUT / f"fk_{config}.png", dpi=120)
    plt.close(fig)


def write(rows):
    path = OUT / "fk_check.csv"
    old = [r for r in csv.DictReader(open(path))] if path.exists() else []
    names = {r["configuration"] for r in rows}
    rows = [r for r in old if r["configuration"] not in names] + rows
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    results = [check(c)[0] for c in sys.argv[1:]]
    for r in results:
        print(r)
    write(results)
