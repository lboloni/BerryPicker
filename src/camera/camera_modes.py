"""What a USB camera can do (Linux, V4L2), and which of its modes gives the best square image.

A camera can offer modes which are squeezed, or which show less of the scene than others,
and it does not tell. So every mode is compared with the largest one, by matching the
image features: the camera must look at a scene with details, and must not move.
"""

import fcntl
import struct

import cv2
import numpy as np


def _query(device, number, size, request):
    """One V4L2 enumeration ioctl; None after the last entry."""
    buffer = bytearray(request.ljust(size, b"\0"))
    try:
        fcntl.ioctl(device, (3 << 30) | (size << 16) | (ord("V") << 8) | number, buffer)
    except OSError:
        return None
    return bytes(buffer)


def _enumerate(device, number, size, request):
    index = 0
    while (entry := _query(device, number, size, struct.pack("I", index) + request)) is not None:
        yield entry
        index += 1


def list_modes(path):
    """All the (format, width, height, fps) of a camera."""
    modes = set()
    with open(path, "rb+", buffering=0) as device:
        for entry in _enumerate(device, 2, 64, struct.pack("I", 1)):
            code = entry[44:48]
            for entry in _enumerate(device, 74, 44, code):
                size = entry[12:20]
                for entry in _enumerate(device, 75, 52, code + size):
                    numerator, denominator = struct.unpack("II", entry[20:28])
                    modes.add((code.decode(), *struct.unpack("II", size), denominator / numerator))
    return sorted(modes)


def open_camera(device, mode):
    """Open a camera in a mode; an error if the camera does something else."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*mode["format"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, mode["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, mode["height"])
    cap.set(cv2.CAP_PROP_FPS, mode["fps"])
    # a longer queue fills up when the images are read more slowly than they come: they get old
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    actual = {
        "format": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS)),
    }
    if actual != mode:
        cap.release()
        raise RuntimeError(f"Camera {device} was set to {mode} but it does {actual}")
    return cap


def square(image, size):
    """The middle of the image, cut to a square and scaled to size."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return cv2.resize(image[top:top + side, left:left + side], size, interpolation=cv2.INTER_AREA)


def compare_modes(path, side, fps=30):
    """Measure the modes with this fps (three times that of the recorder: a camera which is
    read as fast as it sends makes the recorder wait or gives old images) and at least side pixels in the square: a list of
    (mode, aspect, view), best first. aspect is the width of a pixel over its height, 1 if
    not squeezed; view is the height of the scene in the square, in pixels of the largest mode."""
    images = []
    for code, width, height, rate in list_modes(path):
        if rate != fps or min(width, height) < side or code not in ("MJPG", "YUYV"):
            continue
        mode = {"format": code, "width": width, "height": height, "fps": fps}
        cap = open_camera(path, mode)
        for _ in range(15):  # the exposure settles
            _, image = cap.read()
        cap.release()
        images.append((mode, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
    images.sort(key=lambda entry: entry[1].size, reverse=True)

    sift = cv2.SIFT_create(6000, contrastThreshold=0.015)
    points, features = sift.detectAndCompute(images[0][1], None)
    results = []
    for mode, image in images:
        mode_points, mode_features = sift.detectAndCompute(image, None)
        matches = [first for first, second in cv2.BFMatcher().knnMatch(mode_features, features, k=2)
                   if first.distance < 0.75 * second.distance]
        affine, inliers = cv2.estimateAffine2D(
            np.float32([mode_points[match.queryIdx].pt for match in matches]),
            np.float32([points[match.trainIdx].pt for match in matches]))
        if inliers.sum() < 30:
            raise RuntimeError(f"Too few details in the image to measure {mode}")
        results.append((mode, affine[0, 0] / affine[1, 1],
                        min(image.shape) * affine[1, 1]))
    # not squeezed, then the largest view (in steps of 2 %), then the most pixels
    largest = max(view for _, _, view in results)
    results.sort(key=lambda entry: (abs(entry[1] - 1) < 0.02, round(entry[2] / largest * 50),
                                    entry[0]["width"] * entry[0]["height"]), reverse=True)
    return results
