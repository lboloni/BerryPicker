"""usage: python mask_consistency.py   (the measure of DESIGN-ConsistentSegmentation.md)

Consistency of the night masks: per demonstration, the static pixels (the original
video barely changes there: base, mounts, scenery) that the mask includes in some frames;
the share of them that flicker (included in 10-90 % of the frames), and the frame-to-frame
change of the included static area."""
import pathlib, sys, json
import numpy as np, cv2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "consistency"))
from common import DEMOPACKS as D  # noqa: E402
CFG = {"al5d-real": ("random-both-cameras-video", "dev2"), "al5d-oct-sim": ("al5d-simandreal-random-video", "dev039"),
       "so101-side": ("so101-svla-pickplace", "side"), "koch-laptop": ("koch-pickplace-lego", "laptop"),
       "aloha-high": ("aloha-static-coffee-left", "high"), "panda": ("panda-dream-freeform-shuffled", "dev000"),
       "g1": ("g1-left-arm-freeform", "dev000"), "ur5": ("ur5-berkeley-autolab", "image")}
def video(path, n):
    cap = cv2.VideoCapture(str(path)); out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok: break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.array(out, dtype=np.float32)
res = {}
for cfg, (pack, cam) in CFG.items():
    demos = sorted(d for d in (D / f"{pack}-seg").iterdir() if d.is_dir())[:10]
    for kind in ("offline", "realtime"):
        flick, jump, cover = [], [], []
        for demo in demos:
            f = demo / f"masks_{cam}_{kind}.npz"
            if not f.exists(): break
            m = np.unpackbits(np.load(f)["masks"], axis=-1).astype(bool)
            orig = D / pack / demo.name
            v = orig / f"video_{cam}.mp4"
            if v.exists():
                g = video(v, len(m))
            else:
                g = np.array([cv2.imread(str(orig / f"{i:05d}_{cam}.jpg"), 0) for i in range(len(m))], np.float32)
            m = m[:len(g), :g.shape[1], :g.shape[2]]
            static = g.std(0) < 6          # the scene does not move there
            p = m.mean(0)
            touched = static & (p > 0.02)
            if touched.sum() < 50: continue
            flick.append(((p > 0.1) & (p < 0.9))[touched].mean())
            area = (m & static).sum((1, 2)).astype(float)
            jump.append(np.median(np.abs(np.diff(area))) / max(area.mean(), 1))
            cover.append(p[touched].mean())
        if flick:
            res[f"{cfg} {kind}"] = (np.mean(flick), np.mean(jump), np.mean(cover), len(flick))
for k, (fl, j, c, n) in res.items():
    print(f"{k:24s} flicker {fl:.2f}  area jump {j:.3f}  mean inclusion {c:.2f}  ({n} demos)")
