# Random movement of the WidowX 250s

Two datasets of random movement demonstrations, 10 episodes of 10 waypoints each, with the same seeds and speed: one with the real arm, one in Gazebo. The plan is `design/PLAN-WidowXRandomMovement.md` in the CODE-BerryPicker folder of Lotzi-Projects.

`collect_widowx_random.py` collects the episodes, one demonstration per seed. The seeds of the dataset are 73020, 73021 and 73023 to 73030; with 73022 the wrist passes its joint limit between two waypoints and the episode stops, so collect in two parts: `--episodes 2`, then `--first-seed 73023 --episodes 8`. In the `humble` container, with the ROS environment (`src/robot/widowx/INSTALL-WIDOWX.md`):

```
python src/_experimental/_2026_11_widowx_random_movement/collect_widowx_random.py            # the real arm
python src/_experimental/_2026_11_widowx_random_movement/collect_widowx_random.py --gazebo   # with run_gazebo.py running
```

For the Gazebo episodes, the simulation is started with the two virtual cameras:

```
python src/robot/widowx/simulation/run_gazebo.py --camera-model src/_experimental/_2026_11_widowx_random_movement/two_cameras.sdf --image-topic /berrypicker/gazebo/side_camera/image_raw
```

- `two_cameras.sdf`: the front and the side camera, placed like the real ones of 2026-12-26, 13:49 to 14:00. Their positions were fitted to the outline of the arm in the real recordings; if the real cameras are moved, they no longer match. The table, the wall and the light are not modelled.
- The simulated arm must be parked before the first episode. After a fresh start of Gazebo it is not: start and stop the robot once with `startup_pose: hold`.
- **Delay of the images**: the images of a step are older than its joints, by about 0.09 s on the real arm (`capture_time` in the annotation) and about 0.10 s in Gazebo (the recorded `age` and 0.06 s more, measured from the outline of the arm). The demopacks correct it.
- The real arm: clear the space, hand on the power switch, cameras in their final position. The program starts and stops the Interbotix driver.
- The arm parks after every episode. Ctrl-C, once, parks it and ends the collection. After an error or Ctrl-C the driver is left running, since it may still hold the arm: check that the arm is parked, then `pkill -INT -f xsarm_control.launch.py`.
- An interrupted episode leaves an incomplete demonstration in the dataset; delete it before using the dataset, and continue with `--first-seed`.

Exp/runs: `demonstration/_experimental_widowx_random_{real,gazebo}` (the datasets), `demonstration_collector/_experimental_automove_{widowx,gazebo_widowx}_random`, `automove/_experimental_widowx_random_00` (workspace and speed).

## Demopacks

`python src/_experimental/_2026_11_widowx_random_movement/pack_widowx_random.py real` (and `gazebo`) makes the demopack `widowx-random-real` (`widowx-random-gazebo`) and its zip in the demopacks folder. The action of a step is the measured position at the time of its images. An existing pack must be removed first.

The first recordings of 2026-12-26, with the command as the action, are in `_experimental_widowx_random_real_old_format` and `_experimental_widowx_random_gazebo_old_format`; they are not in the packs. In the real ones the front camera images are 0.37 s behind the joints (the Orbbec sent 15 images a second, the recorder read 10, and 4 waited in the queue), the side camera images 0.05 s.
