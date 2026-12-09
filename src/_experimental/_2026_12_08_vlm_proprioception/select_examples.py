"""Compare the ways of choosing the N in-context examples of the VLM by their stand-in scores
(paper repository, design/historic/DESIGN-VLM-ExampleSelection.md), for the configuration, level and
frame_step of a vlm_proprioception run of a flow: random (20 seeds), kmedoids on all the
training frames, and, for each given seed, the random, kmedoids (on the 80% subsample of the
seed) and pose_spread sets of the stages.

usage (from src/): python _experimental/_2026_12_08_vlm_proprioception/select_examples.py \
    <vlm_proprioception run> <flow expruns> <flow results> [seeds, default 0,1,2]"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
Config().set_exprun_path(pathlib.Path(sys.argv[2]))
Config().set_results_path(pathlib.Path(sys.argv[3]))
from visual_proprioception.transfer.transfer_data import load_frames
from _experimental._2026_12_08_vlm_proprioception.vlm_context import to_physical
from _experimental._2026_12_08_vlm_proprioception.vlm_selection import (
    image_features, kmedoids, select_examples, stand_in_scores)

exp = Config().get_experiment("vlm_proprioception", sys.argv[1], create_data_dir=False)
seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
n = exp["n_examples"]
robot = Config().get_experiment(exp["robot_exp"], exp["robot_run"])
training = load_frames(exp["training_data"], exp["image_size"], robot, exp["frame_step"])
testing = load_frames(exp["testing_data"], exp["image_size"], robot, exp["frame_step"])
Y, Yt = training["targets"].numpy(), testing["targets"].numpy()
F, Ft = image_features(training["images"]), image_features(testing["images"])
print(f"{exp['target']}, frame_step {exp['frame_step']}: {len(Y)} training frames, {len(Yt)} test frames, N = {n}")

rows = {}
random = [stand_in_scores(select_examples("random", n, s, features=F).tolist(), F, Y, Ft, Yt) for s in range(20)]
rows["random, mean of 20 seeds"] = pd.DataFrame(random).mean()
rows["random, best of 20 seeds"] = pd.DataFrame(random).min()
all_frames = kmedoids(1 - F @ F.T, n, np.random.default_rng(0))
rows["kmedoids, all frames"] = pd.Series(stand_in_scores(all_frames, F, Y, Ft, Yt))
selections = {"kmedoids, all frames": all_frames}
for seed in seeds:
    for method in ["random", "kmedoids", "pose_spread"]:
        selection = select_examples(method, n, seed, features=F, targets=Y).tolist()
        rows[f"{method}, seed {seed}"] = pd.Series(stand_in_scores(selection, F, Y, Ft, Yt))
        selections[f"{method}, seed {seed}"] = selection
print(f"\nmean of the training set: {np.sqrt(((Y.mean(0) - Yt) ** 2).mean(0)).mean():.3f}")
print("stand-in scores (mean normalized RMSE over the fields; lower is better):")
print(pd.DataFrame(rows).T.round(3).to_string())
for name, selection in selections.items():
    print(f"\n{name}: rows {[int(i) for i in selection]}")
    for i in selection:
        print("  ", {field: round(value, 2) for field, value in to_physical(robot, Y[i].tolist()).items()})
