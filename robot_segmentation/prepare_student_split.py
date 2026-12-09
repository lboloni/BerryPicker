"""usage: python prepare_student_split.py <segmentation_models_path> <configuration>...

PLAN-Norris B4: the split.json of the real-time students (sp_training episodes only), and
video_dev000.mp4 next to the jpgs of the Panda pack (the CLI reads videos)."""
import json, pathlib, sys
import cv2, yaml
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src/_experimental/_2026_12_07_proprio_transfer"))
from contact_sheet import demopacks_path, load_actions
from ranges import split_of
from segmentation_study import config
M = pathlib.Path(sys.argv[1])
for name in sys.argv[2:]:
    _, pack, camera, _, _ = config(name)
    root = demopacks_path() / "ProprioTransfer" / pack
    demos = sorted(d.name for d in root.iterdir() if d.is_dir())
    sp = [d for i, d in enumerate(demos) if split_of(i, len(demos)) == "sp_training"]
    test = [d for i, d in enumerate(demos) if split_of(i, len(demos)) == "vp_testing"]
    n_val = max(1, round(0.2 * len(sp)))
    split = {"pack_path": str(root), "train": sp[:-n_val], "val": sp[-n_val:], "test": test}
    (M / name).mkdir(parents=True, exist_ok=True)
    (M / name / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    if (root / sp[0] / f"00000_{camera}.jpg").exists():
        for demo in demos:
            video = root / demo / f"video_{camera}.mp4"
            if video.exists():
                continue
            count = len(load_actions(root / demo))
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (256, 256))
            for i in range(count):
                out.write(cv2.imread(str(root / demo / f"{i:05d}_{camera}.jpg")))
            out.release()
        print(name, "videos written next to the jpgs")
    print(name, "train", len(split["train"]), "val", len(split["val"]), "episodes")
