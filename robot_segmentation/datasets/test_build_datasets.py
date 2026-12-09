"""Tests of build_datasets.py (PLAN-SegmentedDatasets step S1), on a synthetic pack of 2
demonstrations of 3 frames.

usage: python -m pytest robot_segmentation/datasets"""
import pathlib
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_datasets as bd  # noqa: E402

H, W, STEPS, CAMERA = 48, 64, 3, "side"


def synthetic(seed):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 200, (STEPS, H, W, 3), dtype=np.uint8)
    masks = np.zeros((STEPS, H, W), bool)
    for i in range(STEPS):
        masks[i, 10 + i:30 + i, 20:40] = True
    return frames, masks


class FakeExtender:
    """fills a 10 x 10 corner of the margin, as a rendered robot would"""

    def extend(self, frame, mask, label):
        canvas, synth = bd.blank(frame, mask)
        canvas[:10, :10] = (1, 2, 3)
        synth[:10, :10] = True
        return canvas, synth


class TestFrames(unittest.TestCase):
    def setUp(self):
        self.frames, self.masks = synthetic(0)

    def test_segmented(self):
        out, _ = bd.compute("segmented", self.frames, self.masks)
        np.testing.assert_array_equal(out[self.masks], self.frames[self.masks])
        self.assertTrue((out[~self.masks] == 255).all())

    def test_extended_and_exthidden(self):
        segmented = bd.white(self.frames, self.masks)
        ext, synth = bd.compute("extended", self.frames, self.masks, [None] * STEPS, FakeExtender())
        hidden, _ = bd.compute("exthidden", self.frames, self.masks)
        middle = (slice(None), slice(bd.PAD, bd.PAD + bd.SIZE), slice(bd.PAD, bd.PAD + bd.SIZE))
        for i in range(STEPS):
            np.testing.assert_array_equal(ext[i][middle[1:]], bd.small(segmented[i]))
        np.testing.assert_array_equal(hidden[middle], ext[middle])
        margin = np.ones(ext.shape[1:3], bool)
        margin[middle[1:]] = False
        self.assertTrue((ext[:, margin][~synth[:, margin]] == 255).all())
        self.assertTrue(synth[:, margin].any())
        self.assertFalse(synth[middle].any())
        self.assertTrue((hidden[:, margin] == 255).all())
        no_camera, none = bd.compute("extended", self.frames, self.masks)
        np.testing.assert_array_equal(no_camera, hidden)
        self.assertFalse(none.any())

    def test_background(self):
        out, _ = bd.compute("background", self.frames, self.masks)
        dilated = np.stack([cv2.dilate(m.astype(np.uint8), bd.DILATE) for m in self.masks]).astype(bool)
        np.testing.assert_array_equal(out[~dilated], self.frames[~dilated])
        median = np.median(self.frames[::10].astype(float), axis=0).round()   # every 10th frame
        for i in range(STEPS):
            np.testing.assert_array_equal(out[i][dilated[i]], median[dilated[i]])
        self.assertGreater(dilated.sum(), self.masks.sum())


class TestPack(unittest.TestCase):
    def test_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dst = pathlib.Path(directory, "pack"), pathlib.Path(directory, "pack-segmented")
            src.mkdir()
            (src / "pack.yaml").write_text(yaml.safe_dump(
                {"name": "pack", "cameras": {CAMERA: {"fps": 10, "width": W, "height": H},
                                             "up": {"fps": 10, "width": W, "height": H}}}))
            data = {}
            for k, demo in enumerate(["demo_0", "demo_1"]):
                (src / demo).mkdir()
                (src / demo / "_metadata.yaml").write_text(yaml.safe_dump(
                    {"cameras": [CAMERA, "up"], "maxsteps": STEPS, "stored_as_images": False,
                     "stored_as_video": True}))
                (src / demo / "_action.yaml").write_text(f"- {{joint-position: [{k}]}}\n")
                (src / demo / "_annotation.yaml").write_text("[]\n")
                data[demo] = synthetic(k)
            info = bd.build_pack(src, dst, CAMERA, "segmented", ["demo_0", "demo_1"],
                                 lambda demo: (*data[demo], None))
            self.assertEqual(info["frames"], 2 * STEPS)
            pack = yaml.safe_load(open(dst / "pack-segmented.yaml"))
            self.assertEqual(pack["name"], "pack-segmented")
            self.assertEqual(list(pack["cameras"]), [CAMERA])
            for demo in data:
                for name in bd.YAMLS:
                    self.assertEqual((dst / demo / name).read_bytes(), (src / demo / name).read_bytes())
                video = cv2.VideoCapture(str(dst / demo / f"video_{CAMERA}.mp4"))
                self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), STEPS)
                self.assertEqual(video.get(cv2.CAP_PROP_FPS), 10)
                ok, first = video.read()
                video.release()
                expected = bd.white(*data[demo])[0]
                self.assertLess(np.abs(cv2.cvtColor(first, cv2.COLOR_BGR2RGB).astype(int) - expected).mean(), 12)
                self.assertFalse(list((dst / demo).glob("*.jpg")))
                masks = np.unpackbits(np.load(dst / demo / f"masks_{CAMERA}.npz")["masks"], axis=-1).astype(bool)
                np.testing.assert_array_equal(masks[..., :W], data[demo][1])
            # resumable: a finished demonstration is not rebuilt
            again = bd.build_pack(src, dst, CAMERA, "segmented", ["demo_0", "demo_1"],
                                  lambda demo: self.fail("rebuilt"))
            self.assertEqual(again["frames"], 2 * STEPS)


class TestSTL10(unittest.TestCase):
    def test_split_and_size(self):
        from PIL import Image
        import build_stl10
        images = [Image.fromarray(np.full((96, 96, 3), k, np.uint8)) for k in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            counts = build_stl10.write_images(images, directory, training=3)
            self.assertEqual(counts, {"training": 3, "validation": 2})
            files = sorted(pathlib.Path(directory, "validation").glob("*.png"))
            self.assertEqual([f.name for f in files], ["00003.png", "00004.png"])
            self.assertEqual(Image.open(files[0]).size, (128, 128))


class TestChecks(unittest.TestCase):
    def test_functions(self):
        import check_datasets as cd
        frames, masks = synthetic(0)
        self.assertEqual(cd.share_ok(masks.mean((1, 2))), 1.0)            # 400 of 3072 pixels: 13 %
        self.assertEqual(cd.share_ok(np.zeros(3)), 0.0)
        bright = frames.copy()
        bright[masks] = 250
        self.assertEqual(cd.white_share(bright, masks), 1.0)
        self.assertEqual(cd.white_share(frames, masks), 0.0)
        self.assertEqual(cd.painted_ok(frames, frames, masks), 0.0)        # nothing painted out
        self.assertEqual(cd.painted_ok(frames, 255 - frames, masks), 1.0)
        rows = [("a", 1, "pass"), ("b", 2, "mark")]
        self.assertEqual(cd.status(rows), "mark")
        self.assertEqual(cd.status(rows + [("c", 0, "fail")]), "fail")
        text, checks = cd.report({"so101-side": {"segmented": rows}})
        self.assertEqual(checks, {"so101-side": {"segmented": "mark"}})
        self.assertIn("| segmented | b | 2 | mark |", text)


class TestContactSheet(unittest.TestCase):
    def test_read_back_and_sheet(self):
        import contact_sheets as cs
        with tempfile.TemporaryDirectory() as directory:
            src, dst = pathlib.Path(directory, "pack"), pathlib.Path(directory, "pack-extended")
            src.mkdir()
            (src / "pack.yaml").write_text(yaml.safe_dump({"name": "pack", "cameras": {CAMERA: {
                "fps": 10, "width": W, "height": H}}}))
            (src / "demo").mkdir()
            (src / "demo" / "_metadata.yaml").write_text(yaml.safe_dump(
                {"cameras": [CAMERA], "maxsteps": STEPS, "stored_as_images": False, "stored_as_video": True}))
            (src / "demo" / "_action.yaml").write_text("[]\n")
            (src / "demo" / "_annotation.yaml").write_text("[]\n")
            frames, masks = synthetic(0)
            bd.build_pack(src, dst, CAMERA, "extended", ["demo"], lambda demo: (frames, masks, [None] * STEPS),
                          FakeExtender())
            frame = cs.read_frame(dst, "demo", CAMERA, 1)
            self.assertEqual(frame.shape, (512, 512, 3))
            expected, _ = bd.compute("extended", frames, masks, [None] * STEPS, FakeExtender())
            self.assertLess(np.abs(frame.astype(int) - expected[1]).mean(), 12)
            synth = cs.read_synth(dst, "demo", CAMERA, 1)
            self.assertTrue((synth[:10, :10] == cs.ORANGE).all())
            png = pathlib.Path(directory, "sheet.png")
            cs.sheet([("extended", [frame, synth])], "test", png=png)
            self.assertTrue(png.exists())


if __name__ == "__main__":
    unittest.main()
