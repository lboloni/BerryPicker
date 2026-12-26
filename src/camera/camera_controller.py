#import numpy as np
#from pathlib import Path
import cv2
import logging
from time import monotonic, perf_counter

from camera.camera_modes import open_camera, square

logger = logging.getLogger(__name__)
#import time

class CameraController:
    """This class is used to connect to a specified set of cameras, each in the mode of its view (camera_modes.py). The images are square, cut from the middle. Images are captured from the cameras whenever the update is called. At the same time, it can also save the images to a specific directory and a specific name.
    
    # camera0 - webcam on the computer
    # camera2 - right mounted
    # camera3 - the free floating one
    # camera4 - the center mounted one 
    # cameras = [0, 2, 3, 4]
    # cameras = [0, 2]
    cameras = [4]    
    """
    def __init__(self, exp):
        """
        cameras: a list of numbers which correspond to the capture devices that will be captured
        dimension: the dimension to which the images are scaled down
        """
        self.exp = exp
        self.img_size = exp["saved_image_size"]
        # create the capture devices
        self.caption = "Cameras: "
        self.capture_devs = {}
        if "views" in exp:
            cameras = []
            for view_name, view_config in exp["views"].items():
                if "device" not in view_config:
                    raise ValueError(f"Camera view {view_name} is missing its device")
                if "mode" not in view_config:
                    raise ValueError(f"Camera view {view_name} is missing its mode; Verify_Cameras.ipynb finds the best one")
                cameras.append((view_name, view_config["device"], view_config["mode"]))
        else:
            cameras = [(f"dev{i}", i, exp["mode"]) for i in exp["active_camera_list"]]
        for view_name, device, mode in cameras:
            try:
                self.capture_devs[view_name] = open_camera(device, mode)
            except RuntimeError:
                self.stop()
                raise
            self.caption += f"{view_name} "
            print(f"camera {view_name} on device {device} works")
        self.caption += "Press q to quit"
        self.read_times = {}
        self.capture_times = {}  # when the images were taken, on the clock of monotonic()
        self.last_key = -1
        self.images = {}
        self.visualize = True # if true, visualizes the captured images

    def stop(self):
        """When everything done, release the capture devices and close the windows"""
        for cap in self.capture_devs:
            self.capture_devs[cap].release()
        cv2.destroyAllWindows()

    def update(self):
        """
        Takes captures from all the active cameras, processes them, updates the window and optionally saves the images. Returns the key returned by waitKey()

        This one works, but it breaks down as soon as we have too many cameras
        
        If it returns True, a key to exit was pressed
        """
        self.read_times = {}
        for index in self.capture_devs:
            cap = self.capture_devs[index]
            started = perf_counter()
            try:
                success, image = cap.read()
            finally:
                logger.info("camera[%s] read=%.4fs", index, perf_counter() - started)
            if not success:
                raise RuntimeError(f"No image from camera {index}")
            self.read_times[index] = monotonic()
            self.capture_times[index] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            self.images[index] = square(image, self.img_size)
        if self.visualize:
            started = perf_counter()
            concatenated_image = cv2.hconcat(list(self.images.values()))
            logger.info("camera display hconcat=%.4fs", perf_counter() - started)
            started = perf_counter()
            try:
                cv2.imshow(self.caption, concatenated_image)
            finally:
                logger.info("camera display imshow=%.4fs", perf_counter() - started)
            started = perf_counter()
            try:
                key = cv2.waitKey(1)
            finally:
                logger.info("camera display waitKey=%.4fs", perf_counter() - started)
            self.last_key = key & 0xFF
            return self.last_key == ord('q')
