"""An episode with a missing, repeated or skipped image is refused."""

import pytest

from capture_views import IMAGES, check_complete

STEPS = [1.0, 1.1, 1.2, 1.3]


def recording(directory, missing=()):
    for name in IMAGES:
        for k in range(8, 16):  # 0.8 to 1.5 s
            if (name, k) not in missing:
                (directory / f"{name}_{k / 10:09.3f}.jpg").touch()
    return directory


def test_complete(tmp_path):
    check_complete(recording(tmp_path), STEPS)


@pytest.mark.parametrize("name", IMAGES)
def test_one_missing_image(tmp_path, name):
    with pytest.raises(RuntimeError, match=f"no image of {name} between 1.1 and 1.3"):
        check_complete(recording(tmp_path, [(name, 12)]), STEPS)


@pytest.mark.parametrize("steps", [[1.0, 1.1, 1.1, 1.2], [1.0, 1.1, 1.3]])
def test_repeated_or_skipped_image(tmp_path, steps):
    with pytest.raises(RuntimeError, match="the steps have the images of"):
        check_complete(recording(tmp_path), steps)


def test_missing_end(tmp_path):
    with pytest.raises(RuntimeError, match="do not cover"):
        check_complete(recording(tmp_path, [("wrist", k) for k in (13, 14, 15)]), STEPS)
