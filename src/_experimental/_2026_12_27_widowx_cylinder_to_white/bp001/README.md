# BP-001: how much of the robot and of the red cylinder is in the latent encodings

The programs of the technical report BP-001 of Lotzi-Projects (`CODE-BerryPicker/reports/BP-001-latent-encoding`); its design and plan are in the directory `design` there. The images are the image sets A to F of [views/](../views/).

## Make the images, once

The simulator runs in the `humble` container: `python ../views/run_gazebo_views.py --no-gazebo-gui`.

| Step | Where | Command |
|---|---|---|
| Record the 20 demonstrations with the six cameras, 13 min | container | `python ../views/capture_views.py --out <recordings> --episodes 20` |
| Demopack `widowx-cylinder-white-area-views` | normal venv | `python collect_views.py --recordings <recordings>` |
| Record the pair set; `--pairs 1` for the smoke test, 5 for all | container | `python collect_pairs.py record --out <pairs> --pairs 1` |
| Its demopack | normal venv | `python collect_pairs.py pack --out <pairs> --name widowx-cylinder-white-area-pairs-smoke` |

`record` continues where it stopped.

## Run the flow

In the normal venv:

```bash
python run_bp001.py estimate --smoke    # the stages and their expected time
python run_bp001.py start --smoke       # in the background; continues after an interruption
python run_bp001.py status --smoke      # progress and time left
python run_bp001.py stop --smoke
python run_bp001.py estimates --smoke   # the measured times into estimates.yaml
python run_bp001.py report --smoke --to <directory of the report>
```

Without `--smoke` it is the full run. The workspace is `BP001_smoke` or `BP001_red_cylinder` in the directory of the flows, with `progress.md`, `flow.log`, the results and the executed notebooks.

- Implemented encoders: `vgg19_ptun`, and the references `joints` and `pixels_randproj`. The others come with the full run.
- While the flow runs, `publish.py` commits and pushes `progress.md` to the directory of the report in Lotzi-Projects every 10 minutes if it has changed, and the figures and the report whenever a stage Compare has finished. It works in its own clone in the workspace; `git pull` brings the results here. Its messages are in `publish.log`.
- A stage is finished when its executed notebook has run to the end. To repeat it, delete that notebook.

## Tests

`python -m pytest test_bp001.py`: the measurements on invented latents with known answers, the crops, the report, the progress report and the runner. `python invented_graphs.py <directory>` draws the graphs from the invented latents.
