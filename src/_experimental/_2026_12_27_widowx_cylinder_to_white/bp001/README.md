# BP-001: how much of the robot and of the red cylinder is in the latent encodings

The programs of the technical report BP-001 of Lotzi-Projects (`CODE-BerryPicker/reports/BP-001-latent-encoding`); its design and plan are in the directory `design` there. The images are the image sets A to F of [views/](../views/).

## Make the images, once

The simulator runs in the `humble` container: `python ../views/run_gazebo_views.py --no-gazebo-gui`.

| Step | Where | Command |
|---|---|---|
| Record the 20 demonstrations with the six cameras, 13 min | container | `python ../views/capture_views.py --out <recordings> --episodes 20` |
| Demopack `widowx-cylinder-white-area-views` | normal venv | `python collect_views.py --recordings <recordings>` |
| Record the pair set; `--pairs 1` for the smoke test, 5 for all | container | `python collect_pairs.py record --out <pairs> --pairs 1` |
| Its labels with SAM 3, and their contact sheet | normal venv | `python label_pairs.py --out <pairs> --sheet <file without extension>` |
| Its demopack | normal venv | `python collect_pairs.py pack --out <pairs> --name widowx-cylinder-white-area-pairs-smoke` |

`record` and `label_pairs.py` continue where they stopped.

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

- The encoders are the templates in `expruns/bp001_encoder`: the smoke test has `vgg19_ptun`, `joints` and `pixels_randproj`, the full run all of PLAN-BP-001 §3. The flow writes from them one exp/run for each image set, and for the trained encoders their training run in the camera of the set, for example `sp_vae_neo_256_256px_viewD`.
- While the flow runs, `publish.py` commits and pushes `progress.md` to the directory of the report in Lotzi-Projects every 10 minutes if it has changed, and the figures and the report whenever a stage Compare has finished. It works in its own clone in the workspace; `git pull` brings the results here. Its messages are in `publish.log`.
- A stage is finished when its executed notebook has run to the end. To repeat it, delete that notebook.

## The whole run after "start"

The steps 10 to 15 of PLAN-BP-001 §11 one after the other, without interaction: the labels and the demopack of the smoke test, the smoke test, the rest of the pair set in Gazebo, its labels and demopack, the full run.

```bash
python run_bp001.py all --recording <pairs> --ros <script>    # in the background; continues after an interruption
python run_bp001.py status --all
python run_bp001.py stop --all
```

`<script>` runs its arguments in the ROS environment of the simulator, for example `distrobox enter humble -- bash -c 'source <ros setup>; exec "$@"' bash "$@"`; it is machine-local. The workspace is `BP001_run`: `steps.md` with the table of the steps, `run.log`, `gazebo.log`, and `design/` with the contact sheets of the labels. `publish.py` pushes `progress.md` of the report, the steps and below them the stages of the flow which runs, and the contact sheets.

## The VQ-VAE without collapse

PLAN-BP-001-vq-vae-collapse in Lotzi-Projects: `vq_vae` of the full run, copied from `BP001_red_cylinder`, and its variants `vq_vae_ema` and `vq_vae_cosine` (`sp_vq_vae_ema_128_256px`, `sp_vq_vae_cosine_128_256px`), image sets A to F. The steps 5 to 7 of its §9: the copy, the flow, the measured times.

```bash
python run_bp001.py estimate --vq
python run_bp001.py start --vq      # in the background; continues after an interruption
python run_bp001.py status --vq
python run_bp001.py stop --vq
```

The workspace is `BP001_vq_vae_collapse`, with `steps.md`. `publish.py --here` writes `progress-vq-vae.md` and the appendix `BP-001-appendix-vq-vae.md` with its figures in `appendix-vq-vae-figures/` into the current checkout of Lotzi-Projects, not into a clone; it commits only these files and pushes `main`.

## Tests

`python -m pytest test_bp001.py test_bp001_flow.py`: the measurements on invented latents with known answers, the crops, the labels, the report; the stages, the progress report, the runner and the pushes. `python invented_graphs.py <directory>` draws the graphs from the invented latents.
