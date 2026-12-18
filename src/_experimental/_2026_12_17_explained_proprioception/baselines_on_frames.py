"""
baselines_on_frames.py

The regressor stages (visual_proprioception_transfer) of a flow workspace, scored on exactly the
frames that a VLM stage answered, so that the trained estimators and the VLMs are compared on the
same frames (DESIGN-ExplainedProprioception.md). The regressor stages must test on the same frames
as the VLM stage (testing_data and frame_step), so that a row of predictions.pt is the frame of
the VLM's predictions.csv; the labels are checked to agree.

Writes into the output folder all_results.csv in the format of the comparison (one row per
estimator, seed and field; the mlp rows named by the encoder, then mean and median), which
vlm_report.py and plot_fields.py take as a reference.

Usage: python baselines_on_frames.py <workspace results dir> <VLM stage predictions.csv> <output dir>
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

FIELDS = ["height", "distance", "heading", "wrist_angle", "wrist_rotation", "gripper"]

if __name__ == "__main__":
    results, vlm, out = pathlib.Path(sys.argv[1]), pd.read_csv(sys.argv[2]), pathlib.Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = vlm["frame"].to_numpy()
    truth = vlm[[f"{field}_true" for field in FIELDS]].to_numpy()
    records = []
    for stage in sorted((results / "visual_proprioception_transfer").glob("selfvp_*")):
        exp = yaml.safe_load(open(stage / "exprun.yaml"))
        predictions = torch.load(stage / "predictions.pt", weights_only=False)
        y = predictions["y"].numpy()[rows]
        assert np.abs(y - truth).max() < 1e-5, f"{stage.name}: other frames than the VLM stage"
        for key, value in predictions["pred"].items():
            regressor = key.split("|")[1]
            estimator = exp["method"] if regressor == "mlp" else regressor
            error = np.sqrt(((value.numpy()[rows] - y) ** 2).mean(axis=0))
            records += [{"target": exp["target"], "estimator": estimator, "regressor": regressor, "seed": exp["seed"],
                         "k": "all", "k_all": True, "joint": field, "rmse": float(e), "frames": len(rows),
                         "run": stage.name} for field, e in zip(FIELDS, error)]
    all_results = pd.DataFrame(records).drop_duplicates(["estimator", "seed", "joint"])
    all_results.to_csv(out / "all_results.csv", index=False)
    print(all_results.groupby(["estimator", "joint"]).rmse.mean().unstack()[FIELDS]
          .assign(average=lambda t: t.mean(axis=1)).sort_values("average").round(3))
