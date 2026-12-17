# Which AL5D simulator view is closest to the real cameras dev2 and dev3

2026-12-17. Which of the 112 simulator views of `al5d-simandreal-random-video` (October 2025, `dev000`–`dev111`) sees the robot like the two physical cameras of `random-both-cameras-video` (March 2025, `dev2` and `dev3`)? And what zoom, roll and crop turns the sim image into the real framing? Both packs are in `ProprioTransfer/` of the demopacks.

## In short

- **dev2 → `dev082`** (then `dev094`, `dev070`): **zoom ≈ 2.6× with a crop and a roll of ≈ 165°.** The real dev2 sees the robot from above and close, with the robot filling the frame and cut by its right edge. In every sim view the robot is small and centred, so a crop of about 100 px of the 256 px sim image, upscaled to 256, is needed.
- **dev3 → `dev084`** (then `dev072`, `dev096`, `dev060`): **zoom ≈ 1.65× with a crop and a roll of 180°.** The window is about 153 px, its centre slightly below the image centre. The view from the opposite side (`dev054`, `dev042`, `dev066`) with no roll fits almost as well.
- **Both cameras need a zoom with a crop**, `dev2` much more than `dev3`. Upscaling a 100 px crop to 256 px loses detail. If the sim can be rendered again, a closer camera or a higher resolution for `dev2` would be better than cropping.
- **The two cameras are distinct.** `dev2`'s four best views rank 69th–107th of 112 for `dev3`, and `dev3`'s five best rank 73rd–107th for `dev2` (`views_dev2.csv`, `views_dev3.csv`).
- **The views seem to come in rings of 12 azimuths** (30° apart), at rising elevations. This is inferred from the matches: each camera's best views differ by 12 in their number (`dev070`/`082`/`094`, `dev060`/`072`/`084`/`096`). The second dev3 family is 6 views (180°) away (`dev042`/`054`/`066`). The pack does not record the camera poses.

The real and the sim robot images (the 112 views of one frame, numbered):

![real dev2 and dev3](img/real_dev2_dev3.jpg)

![the 112 simulator views](img/sim_views.jpg)

## Method

1. **Frames.**
   - 8 random frames of each of the 10 real demonstrations, 80 in total; the same frames for `dev2` and `dev3`.
   - For each real frame, the sim frame with the nearest `rc-position-target`. The match uses distance, height, heading and wrist angle in units of their standard deviations, with heading counted double. Gripper and wrist rotation barely change the silhouette.
   - Both packs use the same units and ranges. The median distance of a match is 0.50. The two packs are different recordings, so the poses agree only approximately.
2. **Masks.**
   - `dev2`: the offline masks of `random-both-cameras-video-seg`.
   - `dev3`: SAM 3.1 (`sam3.1_multiplex.pt`, prompt "robot arm"), as in the segmentation pilot.
   - Sim: the difference to each row's median colour, since the sim background is flat grey per row.
3. **Fit.** For each real camera and each sim view, I searched one transform shared by all 80 frames: zoom, roll and shift, i.e. a crop of the sim image.
   - It maximises the mean IoU of the robot masks, at 64 px.
   - A placement counts only if at least 60 % of the sim robot is inside the window (mean over the frames). Without this rule, the `dev2` search zoomed 5–6× onto the sim base alone, which overlaps the real base, and ignored the arm.
   - Stage 1 covered all views: zoom 0.8–9× (18 steps), roll every 30°, every shift. Stage 2 refined zoom (±15 %) and roll (±15°, 5° steps) for each camera's best 10 views.
4. **Checks by eye.** The ranking is fairly flat, and the pose match is only approximate. So I looked at each candidate's examples below and dropped one that was wrong (`dev025` for `dev2`).

The IoU values are low in absolute terms (0.45–0.56), because of the approximate pose match, the masks and the 64 px search. Use them to rank the views, not as a quality measure.

## Results

The crop window is given in sim pixels (256 × 256): its centre `(cx, cy)`, side and roll. To reproduce the real framing, take this window, rotate it by the roll and scale it to 256 × 256. `render_examples.py` (`to_real`) does exactly that.

| camera | rank | view | mean IoU | zoom | roll | crop centre (cx, cy) | crop side | by eye |
|---|---|---|---|---|---|---|---|---|
| dev2 | 1 | `dev082` | 0.531 | 2.57 | 165° | (154, 138) | 100 px | good: arm direction and base match |
| dev2 | 2 | `dev094` | 0.518 | 2.96 | 160° | (149, 143) | 86 px | good: a higher view of the same azimuth |
| dev2 | 3 | `dev070` | 0.501 | 2.38 | 170° | (160, 134) | 108 px | good: a lower view of the same azimuth |
| dev2 | 4 | `dev093` | 0.479 | 2.85 | 185° | (159, 130) | 90 px | acceptable: near top-down, the arm reaches past the real one |
| dev2 | – | `dev025` | 0.476 | 3.16 | 170° | (153, 131) | 81 px | not usable: low side view, the window holds mostly the base |
| dev3 | 1 | `dev084` | 0.557 | 1.67 | 180° | (126, 142) | 153 px | good |
| dev3 | 2 | `dev072` | 0.555 | 1.61 | 180° | (126, 138) | 159 px | good: a lower view of the same azimuth |
| dev3 | 3 | `dev096` | 0.512 | 1.61 | 180° | (126, 155) | 159 px | good: a higher view |
| dev3 | 4 | `dev060` | 0.503 | 1.55 | 180° | (125, 133) | 165 px | good: lower again |
| dev3 | 5 | `dev054` | 0.483 | 1.67 | 0° | (130, 78) | 153 px | good: the opposite azimuth, no roll needed, crop in the upper half |

All runs: `best_dev2.csv` and `best_dev3.csv` (stage 2, top 10); `views_dev2.csv` and `views_dev3.csv` (stage 1, all 112 views).

## Examples

For each candidate, three example frames. Each row shows the **original** pose-matched sim frame with the crop window in red, the **transformed** sim frame (zoomed, rotated and cropped to the real framing) and the real **target** frame. The transform is written above the images and in the line before them. To apply a transform: cut the window of the given side around the crop centre (sim pixels, 256 × 256), rotate it by the roll, and scale it to 256 × 256 (`to_real` in `render_examples.py`).

### dev2

1. `dev082` → `dev2`: zoom 2.57×, roll 165°, crop centre (154, 138), side 100 px, mean IoU 0.531
   ![dev082 to dev2](img/dev2_1_dev082.jpg)

2. `dev094` → `dev2`: zoom 2.96×, roll 160°, crop centre (149, 143), side 86 px, mean IoU 0.518
   ![dev094 to dev2](img/dev2_2_dev094.jpg)

3. `dev070` → `dev2`: zoom 2.38×, roll 170°, crop centre (160, 134), side 108 px, mean IoU 0.501
   ![dev070 to dev2](img/dev2_3_dev070.jpg)

4. `dev093` → `dev2`: zoom 2.85×, roll 185°, crop centre (159, 130), side 90 px, mean IoU 0.478
   ![dev093 to dev2](img/dev2_4_dev093.jpg)

5. `dev025` → `dev2` (not usable, shown for contrast): zoom 3.16×, roll 170°, crop centre (153, 131), side 81 px, mean IoU 0.476
   ![dev025 to dev2](img/dev2_5_dev025.jpg)

### dev3

1. `dev084` → `dev3`: zoom 1.67×, roll 180°, crop centre (126, 142), side 153 px, mean IoU 0.557
   ![dev084 to dev3](img/dev3_1_dev084.jpg)

2. `dev072` → `dev3`: zoom 1.61×, roll 180°, crop centre (126, 138), side 159 px, mean IoU 0.555
   ![dev072 to dev3](img/dev3_2_dev072.jpg)

3. `dev096` → `dev3`: zoom 1.61×, roll 180°, crop centre (126, 155), side 159 px, mean IoU 0.511
   ![dev096 to dev3](img/dev3_3_dev096.jpg)

4. `dev060` → `dev3`: zoom 1.55×, roll 180°, crop centre (125, 133), side 165 px, mean IoU 0.503
   ![dev060 to dev3](img/dev3_4_dev060.jpg)

5. `dev054` → `dev3`: zoom 1.67×, roll 0°, crop centre (130, 78), side 153 px, mean IoU 0.482
   ![dev054 to dev3](img/dev3_5_dev054.jpg)

## Caveats

- **The pose match is approximate.** In some rows the sim arm is bent differently from the real one; the shared transform averages over 80 such pairs.
- **Real lens, sim camera.** The real cameras look like wide-angle webcams, probably with some lens distortion near the edges; this was not measured. A zoom, roll and crop can't reproduce that, only a different sim camera could. For `dev2`, where the robot is close, this matters most.
- **The `dev3` masks** come from SAM 3.1 without the fixes of the `-seg` packs, and occasionally miss cables or include the board.
- **The October pack's physical cameras** (`devR015`…`devR100`) were not compared. They are a different camera setup from the March `dev2`/`dev3`.

## Files

In `src/_experimental/_2026_12_17_al5d_views/`:
- `build_masks.py`: frames, pose matching and masks, written to `<work>/masks.npz`.
- `score_views.py`: the fit, written to `views_<cam>.csv` and `best_<cam>.csv`.
- `render_examples.py`: the images in `img/`.

The working folder is `/mnt/vm_external_10TB/robi/berry_things/al5d_views`. I ran it on Norris, GPU 1, with the BerryPicker venv; it takes about 3 + 17 minutes.
