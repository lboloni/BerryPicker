"""contact_sheet.py (PLAN-Norris-2026-12-18-Weekend, section 9.1): the contact sheet of every configuration of the
registry (store/configs.csv), <out>/datasets/contact_sheet.pdf and one PNG per page (100 dpi).

One row per configuration: the text (id, name, experiment, parent, robot, sim/real, frames, source resolution, label
check, provenance), four frames, and a box for the authors' mark (keep / drop) with the id. The four frames come
from four demonstrations - the first of sp_training, vp_training and vp_testing, and the one at 20 % (the first of
vp_validation) - at a position drawn once per root configuration (seed: the sum of the bytes of its name); a derived
pack shows the same frames as its parent, side by side with it in the order of 9.1.

usage: python contact_sheet.py [out]"""
import csv
import textwrap
import pathlib
import sys

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transform_pack import DATASETS_YAML, PACKS  # noqa: E402

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04"
ROWS = 8
KIND_ORDER = {"base": 0, "reframing": 0, "E1": 1, "E5": 2, "E2": 3, "E3": 4, "cropsim": 4, "E4": 5, "E0": 6}


def root(row, by_name):
    while row["parent"] and row["parent"] in by_name:
        row = by_name[row["parent"]]
    return row


def order(rows):
    """9.1: the base configurations; per parent its E1 factors; the E5 packs; the line-up; twins and simulations
    next to their real counterpart; the imports per family; the second splits last"""
    by_name = {r["name"]: r for r in rows}
    return sorted(rows, key=lambda r: (KIND_ORDER.get(r["experiment"], 1) if r["experiment"] in ("E2", "E0") else 0,
                                       root(r, by_name)["id"], 0 if not r["parent"] else 1,
                                       r["experiment"], r["factor"], r["strength"], r["name"]))


def frames(name, datasets, ref_name):
    c = datasets.get(name)
    if c is None:
        return [None] * 4
    pack = PACKS / pathlib.Path(c["pack"]).name
    ref = PACKS / pathlib.Path(datasets[ref_name]["pack"]).name if ref_name in datasets else pack
    demos = sorted(d.name for d in ref.iterdir() if d.is_dir())
    n = len(demos)
    picks = [demos[0], demos[int(n * 0.4)], demos[int(n * 0.8)], demos[int(n * 0.2)]]
    fraction = np.random.default_rng(sum(ref_name.encode())).uniform(0.1, 0.9)
    out = []
    for demo in picks:
        video = pack / demo / f"video_{c['camera']}.mp4"
        if not video.exists():
            out.append(None)
            continue
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fraction * (cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1)))
        ok, bgr = cap.read()
        out.append(cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB) if ok else None)
    return out


def main(out=OUT):
    rows = list(csv.DictReader(open(PAPER / "results" / "store" / "configs.csv")))
    datasets = yaml.safe_load(open(DATASETS_YAML))["configs"]
    by_name = {r["name"]: r for r in rows}
    rows = order(rows)
    (out / "datasets").mkdir(parents=True, exist_ok=True)
    pdf_path = out / "datasets" / "contact_sheet.pdf"
    with PdfPages(pdf_path) as pdf:
        for page, start in enumerate(range(0, len(rows), ROWS), 1):
            fig = plt.figure(figsize=(11.7, 16.5))          # A3 portrait
            chunk = rows[start:start + ROWS]
            for k, r in enumerate(chunk):
                ims = frames(r["name"], datasets, root(r, by_name)["name"])
                y = 1 - (k + 1) / ROWS
                text = (f"{r['id']}  {r['name']}\n{r['experiment']}" + (f", parent {r['parent']}" if r["parent"] else "")
                        + f"\n{r['robot']}, {r['sim_real']}\n{r['frames']} frames, source {r['source_resolution']}"
                        + f"\nlabel check: {r['label_check']}\n" + "\n".join(textwrap.wrap(r["provenance"], 44)[:3]))
                fig.text(0.01, y + 0.5 / ROWS, text, fontsize=7, va="center", family="monospace")
                for j, im in enumerate(ims):
                    ax = fig.add_axes([0.27 + j * 0.155, y + 0.005, 0.15, 1 / ROWS - 0.01])
                    ax.axis("off")
                    if im is not None:
                        ax.imshow(im)
                    else:
                        ax.text(0.5, 0.5, "no frame", ha="center", va="center", fontsize=7)
                fig.text(0.905, y + 0.5 / ROWS, f"{r['id']}\n\nkeep  [  ]\ndrop  [  ]", fontsize=8, va="center",
                         bbox=dict(boxstyle="square", fc="white", ec="black"))
            fig.text(0.5, 0.995, f"Norris 04: the configurations of the registry, page {page}", ha="center",
                     va="top", fontsize=9)
            pdf.savefig(fig)
            fig.savefig(out / "datasets" / f"contact_sheet_p{page:02d}.png", dpi=100)
            plt.close(fig)
    print(pdf_path, len(rows), "configurations")
    return pdf_path


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
