"""All the graphs which need no images, from the invented latents, to look at their layout.

    python invented_graphs.py <directory>
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

import numpy as np
import pandas as pd

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
import changes
import figures
from invented import invented_latents, invented_table
import probes

LATENTS = {"vgg19_ptun": "both", "joints": "joints", "pixels_randproj": "mixed"}


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    results = {}
    for image_set in "AD":
        table = invented_table(seed=ord(image_set))
        testing = table[table.group == "testing"]
        latents = invented_latents(table)
        for encoder, latent in LATENTS.items():
            predictions = probes.with_truth(probes.run_probes(latents[latent], table, [64, 64], 40, 1), table)
            r = {"metrics": probes.metric_table(predictions, table), "predictions": predictions}
            r["changes"], r["curves"] = changes.run_changes(latents[latent], table)
            results[image_set, encoder] = r
    for name in ("by_image_set", "presence", "position_error", "robot_pose", "change_size", "changed_values"):
        figures.save_figure(getattr(figures, name)(results), out / name)
    for name in ("position_scatter", "position_map"):
        figures.save_figure(getattr(figures, name)(results, "D"), out / name)


if __name__ == "__main__":
    main()
