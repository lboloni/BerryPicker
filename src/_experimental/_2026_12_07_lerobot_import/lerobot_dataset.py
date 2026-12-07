"""Reading a LeRobot dataset (format v3.0) without the lerobot library.

A LeRobot v3.0 dataset is a directory with
- meta/info.json: fps, features (the joint names, the cameras), paths;
- meta/episodes/chunk-XXX/file-XXX.parquet: one row per episode, with the
  range of its frames in the data files (dataset_from_index, dataset_to_index)
  and, per camera, the file and the time range of its frames in the videos;
- data/chunk-XXX/file-XXX.parquet: one row per frame (observation.state,
  action, timestamp, frame_index, episode_index, index);
- videos/<camera key>/chunk-XXX/file-XXX.mp4: the frames of many episodes,
  one after the other.

Needs huggingface_hub (download), pyarrow and av (PyAV, which decodes AV1).
"""

import json
import pathlib

import av
import numpy as np
import pyarrow.parquet as pq


def download(repo_id, local_dir):
    """Download a dataset from the Hugging Face Hub into local_dir; returns the path."""
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(repo_id, repo_type="dataset", local_dir=str(local_dir)))


class LeRobotDataset:
    """A local LeRobot v3.0 dataset."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if not str(self.info.get("codebase_version", "")).startswith("v3"):
            raise ValueError(f"only LeRobot v3 datasets are supported, not "
                             f"{self.info.get('codebase_version')}")
        self.fps = self.info["fps"]
        self.episodes = self._read_all("meta/episodes").sort_values("episode_index") \
            .reset_index(drop=True)
        self._frames = None

    def _read_all(self, subdir):
        files = sorted((self.root / subdir).glob("chunk-*/file-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files in {self.root / subdir}")
        import pandas as pd
        return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)

    @property
    def frames(self):
        """All frames (the data files), sorted by their global index."""
        if self._frames is None:
            self._frames = self._read_all("data").sort_values("index").reset_index(drop=True)
        return self._frames

    @property
    def cameras(self):
        """The video keys, e.g. observation.images.side."""
        return [k for k, f in self.info["features"].items() if f.get("dtype") == "video"]

    def names(self, key="observation.state"):
        """The names of the components of a vector feature."""
        return list(self.info["features"][key]["names"])

    @property
    def robot_type(self):
        return self.info.get("robot_type")

    def episode_frames(self, episode_index):
        """The data rows of one episode, in order."""
        ep = self.episodes[self.episodes["episode_index"] == episode_index].iloc[0]
        f = self.frames
        rows = f[(f["index"] >= ep["dataset_from_index"]) & (f["index"] < ep["dataset_to_index"])]
        return rows.sort_values("frame_index").reset_index(drop=True)

    def video_path(self, camera, chunk, file):
        return self.root / self.info["video_path"].format(
            video_key=camera, chunk_index=int(chunk), file_index=int(file))

    def iter_video_frames(self, camera, episode_indices):
        """Decode the video files of one camera once, and yield
        (episode_index, frame_index, rgb array) for the frames of the given
        episodes. A frame belongs to the episode whose time range in that file
        contains its time; its index is its offset from the start times fps."""
        eps = self.episodes[self.episodes["episode_index"].isin(episode_indices)]
        prefix = f"videos/{camera}/"
        by_file = {}
        for _, ep in eps.iterrows():
            key = (ep[prefix + "chunk_index"], ep[prefix + "file_index"])
            by_file.setdefault(key, []).append(
                (ep[prefix + "from_timestamp"], ep[prefix + "to_timestamp"],
                 int(ep["episode_index"]), int(ep["length"])))
        half = 0.5 / self.fps
        for (chunk, file), ranges in sorted(by_file.items()):
            ranges.sort()
            last = max(r[1] for r in ranges)
            with av.open(str(self.video_path(camera, chunk, file))) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for frame in container.decode(stream):
                    t = frame.time
                    if t is None:
                        continue
                    if t > last + half:
                        break
                    for start, end, episode, length in ranges:
                        if start - half <= t < end - half:
                            index = int(round((t - start) * self.fps))
                            if 0 <= index < length:
                                yield episode, index, frame.to_ndarray(format="rgb24")
                            break
