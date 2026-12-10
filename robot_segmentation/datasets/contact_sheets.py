"""PLAN-SegmentedDatasets step S4 (PLAN-Norris-2026-12-09, W8): the contact sheets of the
derived packs, with the frames read back from the written packs through Demonstration, so that
a sheet shows what an experiment sees.
- contact_sheet_<technique>.pdf/.png: one row per configuration, the same 6 frames; for
  extended, frames where the robot reaches the border of the frame (extension/figures.py),
  otherwise spread over the test episodes (the last 20 % of the demonstrations);
- contact_sheet_compare.pdf: one page per configuration; the rows are original, segmented,
  extended, exthidden and background, and the synth mask of extended in orange.

usage: python contact_sheets.py <out_dir> [<config>...] [--episodes N]   (N: the first N only, as built)"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import build_datasets as bd  # noqa: E402

N = 6
ORANGE = np.array([255, 140, 0], np.uint8)


def read_frame(pack_dir, demo, camera, i):
    """frame i of a demonstration of a pack, as Demonstration reads it: uint8 (H, W, 3)"""
    from demonstration.demonstration import Demonstration
    from sensorprocessing.sp_helper import get_transform_to_sp
    exp = bd.PackExp(pack_dir)
    size = exp["cameras"].get(camera, exp["cameras"].get("all"))   # a pack may give one entry "all"
    transform = get_transform_to_sp({"image_size": [size["height"], size["width"]]})
    tensor, _ = Demonstration(exp, demo).get_image(i, camera=camera, transform=transform)
    return (tensor[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def read_synth(pack_dir, demo, camera, i):
    """the synth mask of frame i as an image: orange where filled in, white elsewhere"""
    synth = np.unpackbits(np.load(pathlib.Path(pack_dir, demo, f"synth_{camera}.npz"))["masks"], axis=-1)[i]
    image = np.full((*synth.shape, 3), 255, np.uint8)
    image[synth.astype(bool)[:, :image.shape[1]]] = ORANGE
    return image


def picks(config, technique, n=N, count=None):
    """(demonstration, frame) pairs: where the robot reaches the border for extended,
    otherwise spread over the test episodes; count: only the first count episodes"""
    if technique == "extended":
        sys.path.insert(0, str(bd.HERE.parent / "extension"))
        from figures import picks as border_picks
        return border_picks(config, n, demos=bd.episodes(config)[:count])
    demos = bd.episodes(config)[:count]
    test = demos[len(demos) * 4 // 5:] or demos
    out = []
    for k in range(n):
        demo = test[k % len(test)]
        steps = bd.maxsteps(bd.DEMOPACKS / bd.CONFIGS[config][0] / demo)
        out.append((demo, int((k + 0.5) * steps / n)))
    return out


def sheet(rows, title, pdf=None, png=None):
    """rows: (label, [images]); one figure, saved to the pdf (a PdfPages) and the png"""
    columns = max(len(images) for _, images in rows)
    fig, axes = plt.subplots(len(rows), columns, figsize=(2 * columns, 2.1 * len(rows)), squeeze=False)
    for r, (label, images) in enumerate(rows):
        for c in range(columns):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(images):
                ax.imshow(images[c])
        axes[r][0].set_title(label, loc="left", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    if pdf is not None:
        pdf.savefig(fig)
    if png is not None:
        fig.savefig(png, dpi=100)
    plt.close(fig)


def pack_dir(config, technique=None):
    pack = bd.CONFIGS[config][0]
    return bd.DEMOPACKS / (pack if technique is None else f"{pack}-{technique}")


def main(out, configs, count=None):
    out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for technique in bd.TECHNIQUES:
        rows = []
        for config in configs:
            camera = bd.CONFIGS[config][1]
            chosen[config, technique] = picks(config, technique, count=count)
            rows.append((config, [read_frame(pack_dir(config, technique), demo, camera, i)
                                  for demo, i in chosen[config, technique]]))
        with PdfPages(out / f"contact_sheet_{technique}.pdf") as pdf:
            sheet(rows, f"{technique}: frames read back from the packs", pdf, out / f"contact_sheet_{technique}.png")
    with PdfPages(out / "contact_sheet_compare.pdf") as pdf:
        for config in configs:
            camera, frames = bd.CONFIGS[config][1], chosen[config, "extended"]
            rows = [("original", [read_frame(pack_dir(config), d, camera, i) for d, i in frames])]
            rows += [(t, [read_frame(pack_dir(config, t), d, camera, i) for d, i in frames]) for t in bd.TECHNIQUES]
            rows.append(("synth (extended)", [read_synth(pack_dir(config, "extended"), d, camera, i) for d, i in frames]))
            sheet(rows, config, pdf)
    print("contact sheets ->", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    count = None
    if "--episodes" in args:
        i = args.index("--episodes")
        count = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    main(pathlib.Path(args[0]), args[1:] or list(bd.CONFIGS), count)
