"""transform_pack.py (PLAN-Norris-2026-12-18-Weekend, section 4.2): one pack of the E1 ladders, a hub's pack with one
visual factor changed at one strength. The labels, demonstrations and split are the hub's: the yaml files of each
demonstration are copied unchanged; only the hub's camera is written, frame by frame. The parameters go into the
pack yaml. The pack is written to <name>.partial and renamed when complete (section 4).

The factors and strengths are those of the table of 4.2. The frames of every pack are 256 x 256.
- the border of shift, roll and tilt is filled with the median colour of the frame's one-pixel border;
- tilt: the homography K R K^-1 of a camera rotation about the horizontal image axis, f for a 60 degree field;
- colour: contrast about the frame's mean and brightness both scaled by a, the hue turned by h degrees
  (strength 3: greyscale, scaled by 0.55);
- background: the robot from the masks of the hub's segmented pack on a plain grey (1), the median background of the
  next hub (2: the median over the frames of the first demonstration of its -background pack), or an STL-10 image,
  a new one per demonstration (3);
- occlusion: two grey squares of half the area each, fixed per demonstration (seed: the demonstration's index).

usage: python transform_pack.py <hub> <factor> <strength>"""
import pathlib
import shutil
import sys

import cv2
import numpy as np
import yaml

PACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
DATASETS_YAML = pathlib.Path(__file__).resolve().parents[3] / "data/expruns/transfer_datasets/proprio_transfer_norris.yaml"
STL10 = PACKS / "_nonrobot" / "stl10" / "training"
HUBS = ["al5d-real", "panda", "so101-side", "ur5-asu"]
NEXT_HUB = {"al5d-real": "panda", "panda": "so101-side", "so101-side": "al5d-real"}   # for background 2
FACTORS = ["zoom", "shift", "roll", "tilt", "colour", "resolution", "background", "occlusion"]
STRENGTHS = {"zoom": [1.25, 1.6, 2.0], "shift": [0.10, 0.20, 0.30], "roll": [10, 30, 90], "tilt": [5, 15, 30],
             "colour": [(0.85, 15), (0.7, 45), "grey"], "resolution": [128, 64, 32],
             "background": ["grey", "next-hub", "stl10"], "occlusion": [0.10, 0.25, 0.40]}
GREY = 128
SIZE = 256


def name(hub, factor, strength):
    return f"{hub}-x-{factor}-{strength}"


def all_packs():
    """the 93 packs in the order of 4.2: strength 2 of every hub, then 1 and 3 of so101-side and panda, then of
    al5d-real and ur5-asu (background is not made for ur5-asu, which has no masks)"""
    order = [(h, f, 2) for h in HUBS for f in FACTORS]
    order += [(h, f, s) for h in ("so101-side", "panda") for s in (1, 3) for f in FACTORS]
    order += [(h, f, s) for h in ("al5d-real", "ur5-asu") for s in (1, 3) for f in FACTORS]
    return [p for p in order if not (p[0] == "ur5-asu" and p[1] == "background")]


def border_colour(img):
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))


def zoom(img, s):
    side = int(round(SIZE / s))
    o = (SIZE - side) // 2
    return cv2.resize(img[o:o + side, o:o + side], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def warp(img, matrix):
    fill = border_colour(img)
    if matrix.shape == (2, 3):
        return cv2.warpAffine(img, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=fill)
    return cv2.warpPerspective(img, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=fill)


def shift(img, p):
    return warp(img, np.float32([[1, 0, p * SIZE], [0, 1, 0]]))


def roll(img, deg):
    return warp(img, cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), deg, 1.0))


def tilt_matrix(deg):
    f = (SIZE / 2) / np.tan(np.radians(30))
    k = np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]])
    a = np.radians(deg)
    r = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return k @ r @ np.linalg.inv(k)


def tilt(img, deg):
    return warp(img, tilt_matrix(deg))


def colour(img, s):
    if s == "grey":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * 0.55
        return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    a, h = s
    f = img.astype(np.float32)
    m = f.mean(axis=(0, 1), keepdims=True)
    f = np.clip(a * (a * (f - m) + m), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(int) + int(round(h / 2))) % 180).astype(np.uint8)   # OpenCV hue: 0-180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def resolution(img, r):
    small = cv2.resize(img, (r, r), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def paste(img, mask, background):
    m = mask[..., None].astype(bool)
    return np.where(m, img, background)


def occlusion_boxes(p, seed):
    """two squares of p/2 of the frame each, not overlapping, fixed per demonstration"""
    rng = np.random.default_rng(seed)
    side = int(round(SIZE * np.sqrt(p / 2)))
    while True:                     # both drawn again until they do not overlap (a central first box can leave no room)
        (x1, y1), (x2, y2) = rng.integers(0, SIZE - side + 1, size=(2, 2)).tolist()
        if x1 + side <= x2 or x2 + side <= x1 or y1 + side <= y2 or y2 + side <= y1:
            return side, [(x1, y1), (x2, y2)]


def occlude(img, side, boxes):
    out = img.copy()
    for x, y in boxes:
        out[y:y + side, x:x + side] = GREY
    return out


def masks_of(demo_dir, camera):
    z = np.load(demo_dir / f"masks_{camera}.npz")
    return np.unpackbits(z["masks"], axis=-1)[..., :int(z["shape"][2])]


def config(name_):
    return yaml.safe_load(open(DATASETS_YAML))["configs"][name_]


def median_background(hub):
    c = config(hub)
    pack = PACKS / (pathlib.Path(c["pack"]).name + "-background")
    demo = sorted(d for d in pack.iterdir() if d.is_dir())[0]
    cap, frames = cv2.VideoCapture(str(demo / f"video_{c['camera']}.mp4")), []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def stl10_image(index):
    files = sorted(STL10.glob("*.png"))
    return cv2.resize(cv2.imread(str(files[index % len(files)])), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def frame_function(factor, strength_value, demo_dir=None, demo_index=0, hub=None, camera=None):
    """the function frame, index -> transformed frame for one demonstration"""
    if factor == "zoom":
        return lambda img, i: zoom(img, strength_value)
    if factor == "shift":
        return lambda img, i: shift(img, strength_value)
    if factor == "roll":
        return lambda img, i: roll(img, strength_value)
    if factor == "tilt":
        return lambda img, i: tilt(img, strength_value)
    if factor == "colour":
        return lambda img, i: colour(img, strength_value)
    if factor == "resolution":
        return lambda img, i: resolution(img, strength_value)
    if factor == "occlusion":
        side, boxes = occlusion_boxes(strength_value, demo_index)
        return lambda img, i: occlude(img, side, boxes)
    if factor == "background":
        seg = PACKS / (pathlib.Path(config(hub)["pack"]).name + "-segmented") / demo_dir.name
        masks = masks_of(seg, camera)
        bg = {"grey": np.full((SIZE, SIZE, 3), GREY, np.uint8), "next-hub": None, "stl10": None}[strength_value]
        if strength_value == "next-hub":
            bg = median_background(NEXT_HUB[hub])
        if strength_value == "stl10":
            bg = stl10_image(demo_index)
        return lambda img, i: paste(img, masks[i], bg)
    raise ValueError(factor)


def write_pack(parent, out_name, frame_fn, info, comment, packs=PACKS):
    """the pack <out_name>: the parent configuration's demonstrations with the yaml files copied and the camera's
    frames transformed by frame_fn(demo_dir, demo_index) -> (frame, index -> frame); written to .partial, renamed at
    the end; an old .partial is moved to _bad_<n>"""
    c = config(parent)
    source, camera = packs / pathlib.Path(c["pack"]).name, c["camera"]
    out = packs / out_name
    if out.exists():
        return out
    partial = packs / (out_name + ".partial")
    if partial.exists():
        n = 1
        while (packs / f"{out_name}_bad_{n}").exists():
            n += 1
        partial.rename(packs / f"{out_name}_bad_{n}")
    partial.mkdir()
    demos = sorted(d for d in source.iterdir() if d.is_dir())
    counts = {}
    for index, d in enumerate(demos):
        o = partial / d.name
        o.mkdir()
        for f in d.glob("_*.yaml"):
            shutil.copy(f, o / f.name)
        fn = frame_fn(d, index)
        cap = cv2.VideoCapture(str(d / f"video_{camera}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        w = cv2.VideoWriter(str(o / f"video_{camera}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE))
        k = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[:2] != (SIZE, SIZE):
                bgr = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            w.write(fn(bgr, k))
            k += 1
        w.release()
        meta = yaml.safe_load(open(d / "_metadata.yaml"))
        meta.update(cameras=[camera], stored_as_images=False, stored_as_video=True)   # only the video is written
        yaml.safe_dump(meta, open(o / "_metadata.yaml", "w"), sort_keys=False)
        counts[d.name] = k
    src_yaml = yaml.safe_load(open(source / f"{source.name}.yaml"))
    pack = {"name": out_name, "robot_exp": src_yaml.get("robot_exp"), "robot_run": src_yaml.get("robot_run"),
            "cameras": {camera: (src_yaml.get("cameras") or {}).get(camera, {"width": SIZE, "height": SIZE})},
            "parent": {"configuration": parent, "pack": source.name, "camera": camera}, **info, "frames": counts}
    with open(partial / f"{out_name}.yaml", "w") as f:
        f.write(comment)
        yaml.safe_dump(pack, f, sort_keys=False)
    partial.rename(out)
    return out


def make(hub, factor, strength, packs=PACKS):
    value = STRENGTHS[factor][strength - 1]
    camera = config(hub)["camera"]
    transform = {"factor": factor, "strength": strength, "value": value if not isinstance(value, tuple)
                 else {"brightness_contrast": value[0], "hue_deg": value[1]}}
    if factor == "background" and value == "next-hub":
        transform["background_of"] = NEXT_HUB[hub]
    comment = (f"# E1 of PLAN-Norris-2026-12-18-Weekend (section 4.2): {hub} with {factor} at strength {strength}.\n"
               "# Labels, demonstrations and split are the parent's; made by BerryPicker src/_experimental/"
               "_2026_12_18_norris_04/transform_pack.py.\n")
    return write_pack(hub, name(hub, factor, strength),
                      lambda d, i: frame_function(factor, value, d, i, hub, camera), {"transform": transform},
                      comment, packs)


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2], int(sys.argv[3])))
