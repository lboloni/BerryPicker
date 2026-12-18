"""
show_marks.py

The part marks of a P2 stage drawn on its test frames, to check by eye whether the VLM finds the
parts (step 0 of DESIGN-ExplainedProprioception.md). One contact sheet, four frames per row; under
each frame its row, the true heading and distance, and the answers.

Usage: python show_marks.py <vlm_proprioception exp/run yaml of a flow workspace> <output png>
"""
import io
import json
import pathlib
import sys

import pandas as pd
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
from visual_proprioception.transfer.transfer_data import load_frames
from _experimental._2026_12_08_vlm_proprioception.vlm_context import png_bytes
from _experimental._2026_12_17_explained_proprioception.analysis import frame_parts
from _experimental._2026_12_17_explained_proprioception.experience import draw_marks

SIZE = 512

if __name__ == "__main__":
    path = pathlib.Path(sys.argv[1]).resolve()
    stage = yaml.safe_load(open(path))
    workspace = path.parents[2]
    Config().set_exprun_path(workspace / "expruns")
    Config().set_results_path(workspace / "results")
    data_dir = workspace / "results" / "vlm_proprioception" / path.stem
    testing = load_frames(stage["testing_data"], [256, 256], None, stage["frame_step"])
    predictions = pd.read_csv(data_dir / "predictions.csv").set_index("frame")
    robot = Config().get_experiment(stage["robot_exp"], stage["robot_run"])
    physical = lambda field, v: robot["POS_MIN"][field] + v * (robot["POS_MAX"][field] - robot["POS_MIN"][field])
    tiles = []
    for line in open(data_dir / "calls.jsonl"):
        call = json.loads(line)
        parts = frame_parts(call["texts"])
        marks = [(name, at) for name, part in parts.items() for at in part["at"]]
        tile = Image.new("RGB", (SIZE, SIZE + 40), "white")
        tile.paste(Image.open(io.BytesIO(draw_marks(png_bytes(testing["images"][call["frame"]]), marks, SIZE))), (0, 0))
        text = f"row {call['frame']}"
        if call["frame"] in predictions.index:
            p = predictions.loc[call["frame"]]
            for field in ["heading", "distance"]:
                answer = "null" if p[f"{field}_fallback"] else f"{physical(field, p[field]):.1f}"
                text += f"  {field} {physical(field, p[f'{field}_true']):.1f} / {answer}"
        ImageDraw.Draw(tile).text((4, SIZE + 4), text + "\n(true / answer)", fill=(0, 0, 0))
        tiles.append(tile)
    sheet = Image.new("RGB", (4 * SIZE, ((len(tiles) + 3) // 4) * (SIZE + 40)), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 4) * SIZE, (i // 4) * (SIZE + 40)))
    sheet.save(sys.argv[2])
    print(len(tiles), "frames")
