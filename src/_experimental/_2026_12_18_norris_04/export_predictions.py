"""export_predictions.py (PLAN-Norris-2026-12-18-Weekend, section 7.2): the per-frame predictions into git.

All the predictions of Norris_04 are 3.0 GB (13,458 runs), above the 500 MB of section 7.2, so only those of the
pairs in the pair table go to git: for each pair of results/store/pairs.csv (run norris-04), the 3 seeds of its
selected method and of the generic encoder of its target, on the test split. Of each run only the regressor of the
pair table (mlp) is kept, at K = 20, 100 and all; the other regressors stay on Norris. One file per target
configuration, <out>/predictions/<target>.csv.gz, with the columns run, method, seed, demo, frame, joint, y,
pred_20, pred_100, pred_all.

usage: python export_predictions.py"""
import pathlib
import re

import pandas as pd
import torch

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04" / "predictions"
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/Norris_04/results/"
                     "visual_proprioception_transfer")
KS = ["20", "100", "all"]
METHOD = re.compile(r"^(control|transfer)-(.+)-from-(.+)$")


def run_names(method, target):
    """the 3 test runs of a method on a target: a transfer or control method, or an R1 generic encoder"""
    g = METHOD.match(method)
    if g:
        return [f"selfvp_{g.group(1)}_{g.group(2)}_{g.group(3)}_to_{target}_L1_s{s}" for s in range(3)]
    return [f"selfvp_{method.lower()}_{target}_L1_s{s}" for s in range(3)]


def needed(pairs):
    """{target: {method}} of the pair table: each pair's selected method and its target's generic encoder"""
    out = {}
    for m, t, g in pairs[["method", "target", "generic"]].drop_duplicates().itertuples(index=False):
        out.setdefault(t, set()).update([m, g])
    return out


def frame_rows(d, run, method, seed, regressor="mlp"):
    """one row per frame and joint of a predictions.pt dict"""
    y = d["y"].numpy()
    out = pd.DataFrame({"demo": d["demo_index"].numpy().repeat(y.shape[1]),
                        "frame": d["frame_index"].numpy().repeat(y.shape[1]),
                        "joint": list(range(y.shape[1])) * y.shape[0], "y": y.reshape(-1)})
    for k in KS:
        out[f"pred_{k}"] = d["pred"][f"{k}|{regressor}"].numpy().reshape(-1)
    out.insert(0, "seed", seed)
    out.insert(0, "method", method)
    out.insert(0, "run", run)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(PAPER / "results" / "store" / "pairs.csv")
    pairs = pairs[pairs.run == "norris-04"]
    missing, total = [], 0
    for t, methods in sorted(needed(pairs).items()):
        parts = []
        for m in sorted(methods):
            for s, r in enumerate(run_names(m, t)):
                f = FLOWS / r / "predictions.pt"
                if not f.exists():
                    missing.append(r)
                    continue
                parts.append(frame_rows(torch.load(f, weights_only=False), r, m, s))
        if parts:
            path = OUT / f"{t}.csv.gz"
            pd.concat(parts).to_csv(path, index=False, float_format="%.5g")
            total += path.stat().st_size
    (OUT / "README.md").write_text(__doc__.split("usage")[0].replace('"""', "") +
                                   f"\nTotal {total / 1e6:.0f} MB. Runs missing on Norris: {len(missing)}"
                                   + ("" if not missing else " (" + ", ".join(missing[:20]) + ")") + ".\n")
    print(f"{total / 1e6:.0f} MB, missing {len(missing)}")


if __name__ == "__main__":
    main()
