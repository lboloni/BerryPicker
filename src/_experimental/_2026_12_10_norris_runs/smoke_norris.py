"""smoke_norris.py (PLAN-Norris-2026-12-09, phase 2, section 7): the smoke test. Every component
runs once, end to end, at the smoke settings; the numbers mean nothing. The components are units of
the real driver (norris_driver.Driver), with their own work directory, outputs and workspace
Norris_02_smoke, so that the smoke test also runs the driver.

- the derived packs: the first 5 episodes of so101-side and koch-laptop (5 is the least that fills
  the four split groups of the variants' flows), the first of al5d-real; they are written into
  <demopacks>, where phase 4 resumes them (build_datasets.py skips a finished episode);
- the STL-10 set: 100 images (90 training, 10 validation) into <out>/stl10, not <demopacks>;
- the flow units: so101-side at L1, koch-laptop -> so101-side, so101-side -> so101-up; the R1 of
  koch-laptop and so101-up, so that distance.py has the 3 configurations D-A needs;
- the analysis scripts on the smoke workspace, and distance.py on a random 8 x 8 matrix.

usage: python smoke_norris.py [--work DIR] [--out DIR]
       python smoke_norris.py --stl10 DIR        (the 100 images)
       python smoke_norris.py --random-distance DIR"""
import argparse
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import norris_driver as nd  # noqa: E402

WORKSPACE = "Norris_02_smoke"
SETTINGS = {"workspace": WORKSPACE, "seeds": [0], "frame_step": 25, "k_shots": [20, None],
            "regressors": ["mlp", "ridge", "knn"], "regressor_steps": 50, "latent": 32, "epochs_sp": 1,
            "epochs_vae": 1, "datasets_run": "proprio_transfer_norris", "sp_max_demos": 1}
ONE = {"vgg19": [{"epochs": 1, "learning_rate": 0.001}], "vit": [{"epochs": 1, "learning_rate": 0.0001}],
       "ft-vgg19": [{"epochs": 1, "learning_rate": 0.0001}], "ft-vit": [{"epochs": 1, "learning_rate": 0.0001}]}
PAIR = ["koch-laptop", "so101-side", "L1"]


def units(work, out):
    u = nd.Units(work, out, SETTINGS)
    ws = nd.FLOWS / WORKSPACE
    flow = lambda name, phase, params, needs=(): u.flow(name, phase, 1, dict(params, sp_max_demos=1), needs)  # noqa: E731
    # the datasets
    build = lambda config, n: u.add(f"smoke-build-{config}", 4, 1, [  # noqa: E731
        nd.PYTHON, str(nd.DATASETS / "build_datasets.py"), config, *nd.TECHNIQUES, "--episodes", str(n)])
    builds = [build("so101-side", 5), build("koch-laptop", 5), build("al5d-real", 1)]
    stl = u.add("smoke-stl10", 4, 1, u.script("smoke_norris.py", "--stl10", out / "stl10"))
    sheets = [config for config in ("so101-side", "koch-laptop", "al5d-real")]
    u.add("smoke-contact-sheets", 4, 1, [nd.PYTHON, str(nd.DATASETS / "contact_sheets.py"), out / "datasets",
                                         *sheets, "--episodes", "1"], needs=builds,
          expects=[out / "datasets" / "contact_sheet_compare.pdf"])
    u.add("smoke-checks", 4, 1, [nd.PYTHON, str(nd.DATASETS / "check_datasets.py"), out / "datasets", *sheets,
                                 "--episodes", "1"], needs=builds, expects=[out / "datasets" / "checks.yaml"])
    # the own encoders: the calibration, then every kind with R1, B4 and the generic variants
    cal = flow("smoke-calibration", 5, {"configs": ["so101-side"], "levels": ["L1"], "r1": ["vgg19", "vit"],
                                        "calibration": ONE})
    calibrate = u.add("smoke-calibrate", 5, 1, u.script("calibrate.py", ws, out), needs=[cal],
                      expects=[out / "calibration.yaml"])
    own = flow("smoke-own", 6, {"configs": ["so101-side"], "levels": ["L1"], "encoders": nd.KINDS4,
                                "r1": ["vgg19", "vit"], "b4": ["so101-side"], "generic": ["so101-side"]},
               [calibrate])
    r1_others = flow("smoke-r1-others", 6, {"configs": ["koch-laptop", "so101-up"], "levels": ["L1"],
                                            "r1": ["vgg19", "vit"]})   # D-A needs 3 configurations
    choose = u.add("smoke-choose-own", 6, 1, u.script("choose_own.py", ws, out), needs=[own],
                   expects=[out / "own_encoder.yaml"])
    # the controls C1, C2; the transfers T-F1, T-FT1, T-C, T-W; the variants
    controls = flow("smoke-controls", 7, {"configs": [], "levels": ["L1"], "half": ["so101-side"],
                                          "controls": [["so101-side", "so101-up", "L1"]],
                                          "transfer_kinds": nd.KINDS4}, [own])
    transfers = flow("smoke-transfers", 8, {"configs": [], "transfer_kinds": nd.KINDS4, "transfers": [PAIR],
                                            "concat": ["vgg19", "vit"], "warm": ["vgg19", "vit"]}, [own])
    variants = flow("smoke-variants", 10, {"configs": [], "transfer_kinds": ["vgg19", "vit"],
                                           "transfers": [PAIR + [v] for v in ("seg->orig", "seg->seg",
                                                                              "exth->exth", "ext->ext")]},
                    builds + [own])
    # the VAEs, T-S1, T-S2 and the non-robot VAEs
    vae = flow("smoke-vae", 9, {"configs": ["so101-side"], "levels": ["L1"], "vae": ["so101-side"]})
    vae_t = flow("smoke-vae-transfers", 9, {"configs": [], "transfer_kinds": ["vae-gan", "vae-neo"],
                                            "transfers": [PAIR]}, [vae])
    nonrobot = flow("smoke-nonrobot", 9, {"configs": [], "levels": ["L1"], "nonrobot_vae": ["so101-side"],
                                          "bg_sources": ["so101-side", "koch-laptop"],
                                          "stl10_dir": str(out / "stl10")}, builds + [stl, vae])
    flows = [cal, own, r1_others, controls, transfers, variants, vae, vae_t, nonrobot]
    # the analyses
    collect = u.add("smoke-collect", 12, 1, u.script("collect.py", ws, out), needs=flows,
                    expects=[out / "all_results.csv"])
    for script in ("per_dimension", "analyze_latents", "bootstrap"):
        u.add(f"smoke-{script}", 12, 1, u.script(f"{script}.py", ws, out / script), needs=[collect])
    u.add("smoke-gates", 12, 1, u.script("gates.py", ws, out), needs=[collect, choose],
          expects=[out / "GATES.yaml"])
    u.add("smoke-distance", 12, 1, u.script("distance.py", ws, out / "distance", "a"), needs=[collect])
    u.add("smoke-distance-random", 12, 1, u.script("smoke_norris.py", "--random-distance", out / "distance_random"))
    u.add("smoke-report", 14, 1, u.script("report_norris.py", ws, out), needs=["smoke-gates"],
          expects=[out / "SUMMARY.md"])
    for unit in u.units:
        unit["expects"] = [str(e) for e in unit["expects"]]
        unit["command"] = [str(c) for c in unit["command"]]
    return u.units


def stl10(out, count=100, training=90):
    sys.path.insert(0, str(nd.DATASETS))
    import build_stl10
    from torchvision.datasets import STL10
    dataset = STL10(root=str(build_stl10.WORK / "stl10"), split="train", download=True)
    images = itertools.islice((image for image, _ in dataset), count)
    print(build_stl10.write_images(images, out, training=training), "->", out)


def random_distance(out):
    """distance.py's matrix analyses on a random 8 x 8 matrix: the closure, the metric test, the
    Mantel test, the MDS map, the tree and the heat map"""
    import distance
    import pandas as pd
    rng = np.random.default_rng(0)
    names = [f"r{i}" for i in range(8)]
    w = rng.uniform(0.2, 1.0, (8, 8))
    w = (w + w.T) / 2
    np.fill_diagonal(w, 0)
    d = pd.DataFrame(distance.closure(w), names, names)
    loss = pd.DataFrame(rng.uniform(0, 1, (8, 8)), names, names)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "random.csv")
    print("metric:", distance.is_metric(d.values), "mantel:", distance.mantel(d, loss, permutations=200))
    print("stress:", distance.plot_map(d, "random 8 x 8", out / "random_map.png"))
    distance.plot_tree_and_heat(d, "random 8 x 8", out / "random")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=str(nd.PAPER / "build" / "norris_smoke"))
    parser.add_argument("--out", default=str(nd.PAPER / "build" / "norris_smoke" / "out"))
    parser.add_argument("--stl10")
    parser.add_argument("--random-distance")
    a = parser.parse_args()
    if a.stl10:
        stl10(pathlib.Path(a.stl10))
    elif a.random_distance:
        random_distance(pathlib.Path(a.random_distance))
    else:
        work, out = pathlib.Path(a.work), pathlib.Path(a.out)
        paper = work / "paper"                     # the smoke's own PROGRESS-Norris.md, not the paper's
        (paper / "design").mkdir(parents=True, exist_ok=True)
        nd.Driver(work, out, paper=paper, git=False, settings=SETTINGS, units=units(work, out),
                  report=False).loop()
