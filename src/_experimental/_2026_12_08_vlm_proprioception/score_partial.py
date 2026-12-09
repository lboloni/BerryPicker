"""Score a VLM stage that was stopped before it answered every frame (the Thinking stage of
VLM_norris_02): its parsed answers in calls.jsonl, against other stages of the flow and the mean
of the training set, on the frames it answered.

usage (from src/): python _experimental/_2026_12_08_vlm_proprioception/score_partial.py \
    <stopped vlm_proprioception run> <flow expruns> <flow results> <other run> [<other run> ...]"""
import json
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
from _experimental._2026_12_08_vlm_proprioception.vlm_context import ParseFailure, parse_answer, to_normalized

exp = Config().get_experiment("vlm_proprioception", sys.argv[1], create_data_dir=False)
robot = Config().get_experiment(exp["robot_exp"], exp["robot_run"])
fields = robot["JOINTS"]
calls = [json.loads(line) for line in open(pathlib.Path(exp["data_dir"]) / "calls.jsonl")]
answers = {}
for call in calls:
    try:
        answers[call["frame"]] = to_normalized(robot, parse_answer(call["texts"][-1], fields)[0])
    except ParseFailure:
        pass
frames = sorted(answers)
print(f"{sys.argv[1]}: {len(calls)} frames asked, {len(frames)} answered, {len(calls) - len(frames)} without an answer; "
      f"median {np.median([c['seconds'] for c in calls]):.0f} s per frame")

others = {run: pd.read_csv(pathlib.Path(Config().get_experiment("vlm_proprioception", run, create_data_dir=False)["data_dir"])
                           / "predictions.csv").set_index("frame") for run in sys.argv[4:]}
first = next(iter(others.values()))
truth = first.loc[frames, [f"{f}_true" for f in fields]].to_numpy()
training = load_frames(exp["training_data"], exp["image_size"], robot, exp["frame_step"])
estimates = {"mean of the training set": np.tile(training["targets"].numpy().mean(0), (len(frames), 1)),
             exp["condition"]: np.array([answers[f] for f in frames])}
for run, predictions in others.items():
    estimates[run] = predictions.loc[frames, fields].to_numpy()

rows = {}
for name, value in estimates.items():
    rmse = np.sqrt(((value - truth) ** 2).mean(0))
    correlation = [np.corrcoef(value[:, j], truth[:, j])[0, 1] if value[:, j].std() > 0 else np.nan for j in range(len(fields))]
    rows[name] = {"mean RMSE": rmse.mean(), **{f"RMSE {f}": r for f, r in zip(fields, rmse)},
                  **{f"corr {f}": c for f, c in zip(fields, correlation)}}
print(f"\nOn the {len(frames)} answered frames (normalized RMSE; correlation with the truth):")
print(pd.DataFrame(rows).T.round(3).to_markdown())
