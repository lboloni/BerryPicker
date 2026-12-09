"""Contact sheets of the night run on Norris (PLAN-Norris, 2026-12-08): for
each robot configuration with a segmented variant, n sample frames as columns;
the rows are the original frame, the offline segmentation (the -seg source
configuration), the real-time segmentation (the -segrt target configuration;
only for the targets) and the labels the night run regressed (the levels of
the configuration in the transfer_datasets run proprio_transfer_norris).

The same frames in every row: the segmented packs <pack>-seg hold the same
demonstrations and frame indices as the original packs.

usage: python night_contact_sheet.py <out_dir> [n]
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from contact_sheet import (LEVEL_NAMES, _fmt, al5d_levels, choose_samples, demopacks_path,  # noqa: E402
                           joint_levels, load_actions, load_frame)

HERE = pathlib.Path(__file__).parent
CHOICE = yaml.safe_load(open(HERE / "segmentation_choice.yaml"))
METHODS = {"sam3": "SAM 3.1 (prompted)", "yolo_al5d": "YOLO26 student of the AL5D",
           "yolo_own": "own YOLO26 student\n(on SAM 3.1 labels)"}

# config, robot, pack, camera, label kind, the levels used in the night run
CONFIGS = [
    ("al5d-real", "AL5D (real, March 2025)", "random-both-cameras-video", "dev2", "al5d", ["L0", "L1", "L2", "L3"]),
    ("al5d-oct-sim", "AL5D (sim, October 2025)", "al5d-simandreal-random-video", "dev039", "al5d", ["L1", "L2", "L3"]),
    ("so101-side", "SO-101", "so101-svla-pickplace", "side", "lerobot", ["L1"]),
    ("koch-laptop", "Koch v1.1", "koch-pickplace-lego", "laptop", "deg", ["L1"]),
    ("aloha-high", "ViperX 300 (static ALOHA, left arm)", "aloha-static-coffee-left", "high", "rad", ["L1"]),
    ("panda", "Franka Panda (DREAM)", "panda-dream-freeform-shuffled", "dev000", "rad", ["L1"]),
    ("g1", "Unitree G1, left arm", "g1-left-arm-freeform", "dev000", "rad", ["L1"]),
    ("ur5", "UR5 (berkeley_autolab_ur5)", "ur5-berkeley-autolab", "image", "pose", ["L3"]),
]


def labels(kind, action, levels):
    if kind == "al5d":
        lv = al5d_levels(action)
    elif kind == "pose":
        lv = {"L3": _fmt(action["joint-position"], digits=3) + "\n(m; quaternion; gripper)"}
    else:
        lv = joint_levels(action, joint_units=kind)
    return {level: lv[level] for level in levels}


def sheet(config, robot, pack, camera, kind, levels, root, n=6, seed=0):
    seg_dir = root / f"{pack}-seg"
    samples = choose_samples(seg_dir, n, seed)
    choice = CHOICE["configs"][config]
    target = config in CHOICE["targets"]
    rows = [("original", camera, root / pack, f"original\n({config})"),
            ("offline", f"{camera}_offline", seg_dir,
             f"offline\n({config}-seg)\n{METHODS[choice['offline']]}")]
    if target:
        rows.append(("realtime", f"{camera}_realtime", seg_dir,
                     f"real time\n({config}-segrt)\n{METHODS[choice['realtime']]}"))
    heights = [2.4] * len(rows) + [1.0 + 0.12 * (8 if kind != "al5d" else 7)] * len(levels)
    fig, axes = plt.subplots(len(rows) + len(levels), n, figsize=(2.0 + 2.4 * n, 0.8 + sum(heights)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for col, (demo, idx) in enumerate(samples):
        action = load_actions(demo)[idx]
        for r, (_, cam, pack_dir, label) in enumerate(rows):
            ax = axes[r, col]
            ax.imshow(load_frame(pack_dir / demo.name, cam, idx))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{demo.name}, frame {idx}", fontsize=8)
            if col == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
        for j, (level, text) in enumerate(labels(kind, action, levels).items()):
            ax = axes[len(rows) + j, col]
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.0, 1.0, text, va="top", ha="left", family="monospace", fontsize=7,
                    transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel(LEVEL_NAMES[level].replace(" ", "\n", 1), rotation=0, ha="right",
                              va="center", fontsize=8, weight="bold")
    note = "" if target else " (a source only: no real-time segmentation was used)"
    fig.suptitle(f"{robot}: {config}, camera {camera}{note}\npacks ProprioTransfer/{pack} and {pack}-seg",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def main(out_dir, n=6):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = demopacks_path() / "ProprioTransfer"
    with PdfPages(out / "night_contact_sheets.pdf") as pdf:
        for spec in CONFIGS:
            fig = sheet(*spec, root=root, n=int(n))
            fig.savefig(out / f"night_contact_sheet_{spec[0]}.png", dpi=110)
            fig.savefig(out / f"night_contact_sheet_{spec[0]}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
            print("written", spec[0])


if __name__ == "__main__":
    main(*sys.argv[1:])
