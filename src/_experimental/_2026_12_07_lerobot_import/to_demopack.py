"""Converting a LeRobot dataset into a BerryPicker demonstration pack.

The pack has the layout of the other imported packs (for example
g1-left-arm-freeform):

    <pack>/<pack>.yaml            name, robot_exp, robot_run, cameras, source
    <pack>/dataset_info.yaml      min, max, mean of each joint
    <pack>/<demo>/_action.yaml    one entry per frame: joint-position, lerobot-action
    <pack>/<demo>/_annotation.yaml
    <pack>/<demo>/_metadata.yaml  cameras, maxsteps, stored_as_images
    <pack>/<demo>/{i:05d}_{camera}.jpg

One demonstration per episode. The frames are resampled from the dataset's
rate to ``fps`` by taking every k-th frame, and resized to ``size`` x ``size``
(the aspect ratio is not kept, as in the other imported packs).

``min_change``: like ``record_only_movement`` of the AL5D recorder, a frame is
kept only if some joint moved by at least this much (in the dataset's units)
since the last kept frame; the first frame of an episode is always kept. This
drops the near-identical frames of an arm at rest.
"""

import datetime
import pathlib

import cv2
import numpy as np
import yaml

from lerobot_dataset import LeRobotDataset


def _short(name):
    """shoulder_pan.pos -> shoulder_pan"""
    return name[:-4] if name.endswith(".pos") else name


def keep_moving(states, min_change):
    """Indices of the rows to keep: the first, then each row that differs from
    the last kept one by at least min_change in some component."""
    kept = [0]
    for i in range(1, len(states)):
        if np.abs(states[i] - states[kept[-1]]).max() >= min_change:
            kept.append(i)
    return kept


def convert(dataset: LeRobotDataset, pack_dir, episodes, cameras, fps=10, size=256,
            robot_exp="robot_so101", robot_run="follower_00", comment="", units="",
            min_change=0.0, rename=None):
    """Write the pack. ``cameras`` maps the dataset's video keys to BerryPicker
    camera names, e.g. {"observation.images.side": "side"}. ``rename`` maps the
    dataset's joint names to the names written (e.g. the Koch's motor_0 ->
    shoulder_pan); it is recorded in the pack yaml. Returns a summary."""
    pack_dir = pathlib.Path(pack_dir)
    if pack_dir.exists() and any(pack_dir.iterdir()):
        raise FileExistsError(f"{pack_dir} exists and is not empty")
    pack_dir.mkdir(parents=True, exist_ok=True)
    step = dataset.fps / fps
    if abs(step - round(step)) > 1e-6:
        raise ValueError(f"the dataset rate {dataset.fps} is not a multiple of {fps}")
    step = int(round(step))
    rename = rename or {}
    state_names = [rename.get(_short(n), _short(n)) for n in dataset.names("observation.state")]
    action_names = [rename.get(_short(n), _short(n)) for n in dataset.names("action")] \
        if "action" in dataset.info["features"] else None

    demo_dirs, all_states, kept_index = {}, [], {}
    for i, episode in enumerate(episodes):
        demo = pack_dir / f"episode_{episode:05d}"
        demo.mkdir()
        demo_dirs[episode] = demo
        rows = dataset.episode_frames(episode).iloc[::step]
        states = np.stack(rows["observation.state"].to_numpy())
        keep = keep_moving(states, min_change) if min_change > 0 else list(range(len(rows)))
        rows = rows.iloc[keep]
        # source frame index -> output frame number
        kept_index[episode] = {int(fi): n for n, fi in enumerate(rows["frame_index"])}
        actions = []
        for _, row in rows.iterrows():
            entry = {"joint-position": {n: float(v) for n, v in
                                        zip(state_names, row["observation.state"])}}
            if action_names is not None:
                entry["lerobot-action"] = {n: float(v) for n, v in
                                           zip(action_names, row["action"])}
            entry["time"] = float(row["timestamp"])
            actions.append(entry)
            all_states.append(row["observation.state"])
        with open(demo / "_action.yaml", "w") as f:
            yaml.safe_dump(actions, f, sort_keys=False)
        with open(demo / "_annotation.yaml", "w") as f:
            yaml.safe_dump([{"comment": "", "labels": [], "reward": 0.0}] * len(actions), f)
        with open(demo / "_metadata.yaml", "w") as f:
            yaml.safe_dump({"cameras": list(cameras.values()), "maxsteps": len(actions),
                            "stored_as_images": True, "stored_as_video": False,
                            "lerobot_episode": int(episode)}, f, sort_keys=False)

    counts = {}
    for key, name in cameras.items():
        for episode, index, rgb in dataset.iter_video_frames(key, episodes):
            out_index = kept_index[episode].get(index)
            if out_index is None:
                continue
            small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            out = demo_dirs[episode] / f"{out_index:05d}_{name}.jpg"
            cv2.imwrite(str(out), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            counts[(episode, name)] = counts.get((episode, name), 0) + 1

    # every labelled frame must have its images
    missing = []
    for episode, demo in demo_dirs.items():
        n = len(yaml.safe_load(open(demo / "_action.yaml")))
        for name in cameras.values():
            if counts.get((episode, name), 0) != n:
                missing.append((episode, name, counts.get((episode, name), 0), n))
    if missing:
        raise RuntimeError(f"frames and labels do not match: {missing[:5]}")

    states = np.stack(all_states)
    with open(pack_dir / "dataset_info.yaml", "w") as f:
        yaml.safe_dump({n: {"min": float(states[:, j].min()), "max": float(states[:, j].max()),
                            "mean": float(states[:, j].mean())}
                        for j, n in enumerate(state_names)}, f, sort_keys=False)
    description = {
        "name": pack_dir.name,
        "robot_exp": robot_exp,
        "robot_run": robot_run,
        "cameras": {name: {"fps": fps, "width": size, "height": size}
                    for name in cameras.values()},
        "source": {
            "lerobot_dataset": str(dataset.root.name),
            "robot_type": dataset.robot_type,
            "fps": dataset.fps,
            "episodes": [int(e) for e in episodes],
            "cameras": dict(cameras),
            "units": units,
            "every_kth_frame": step,
            "min_change": min_change,
            "renamed_joints": dict(rename),
            "imported":datetime.date.today().isoformat(),
            "made_by": "src/_experimental/_2026_12_07_lerobot_import/to_demopack.py",
        },
    }
    with open(pack_dir / f"{pack_dir.name}.yaml", "w") as f:
        if comment:
            f.write("".join(f"# {line}\n" for line in comment.splitlines()))
        yaml.safe_dump(description, f, sort_keys=False)
    return {"demos": len(demo_dirs), "frames": len(states), "cameras": list(cameras.values())}
