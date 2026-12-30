"""All the graphs which need no images, from the invented latents, to look at their layout.

    python invented_graphs.py <directory>
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
import changes
import figures
from invented import invented_latents, invented_table
import probes

LATENTS = {"vgg19_ptun": "both", "joints": "joints", "pixels_randproj": "mixed"}


def save(figure, path):
    figure.suptitle("Invented latents, not results", color="#c00000", y=1.12, fontweight="bold")
    figures.save_figure(figure, path)


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    results = {}
    for image_set in "AD":
        table = invented_table(seed=ord(image_set))
        latents = invented_latents(table)
        for encoder, latent in LATENTS.items():
            predictions = probes.with_truth(probes.run_probes(latents[latent], table, [64, 64], 40, 1, image_set), table)
            r = {"metrics": probes.metric_table(predictions, table), "predictions": predictions}
            r["changes"], r["curves"] = changes.run_changes(latents[latent], table)
            results[image_set, encoder] = r
    for name in ("by_image_set", "presence", "position_error", "robot_pose", "fingers", "change_size", "changed_values"):
        save(getattr(figures, name)(results), out / name)
    for name in ("position_scatter", "position_map"):
        save(getattr(figures, name)(results, "A"), out / name)


if __name__ == "__main__":
    main()
