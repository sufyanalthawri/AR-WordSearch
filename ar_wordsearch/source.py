
import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .utils import read_image


class VideoSource:
    """Unified Video Source (T1): Webcam, Video, Image Folder, Single Image, or Dynamic Demo."""

    def __init__(self, source: str, words: List[str], arabic: bool = False,
                 bent: bool = False, loop: bool = False, width: int = 720, height: int =  1280):
        self.source = str(source)
        self.loop = loop
        self.mode = "demo"
        self.cap = None
        self.files: List[str] = []
        self.idx = 0
        self.src_fps = 30.0
        self._demo_paper = None
        self._demo_grid_pts = None
        self._demo_t = 0
        self._single_img = None

        if self.source.lower() == "demo":
            self._init_demo(words, arabic=arabic, bent=bent)
        elif os.path.isdir(self.source):
            self.mode = "folder"
            self.files = [
                os.path.join(self.source, f)
                for f in sorted(os.listdir(self.source))
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
            ]
            if not self.files:
                raise ValueError(f"No images in folder: {self.source}")
        elif os.path.isfile(self.source) and self.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            self.mode = "image"
            self._single_img = read_image(self.source)
            if self._single_img is None:
                raise ValueError(f"Cannot read image: {self.source}")
        else:
            is_cam = self.source.isdigit()
            self.cap = cv2.VideoCapture(int(self.source) if is_cam else self.source)
            if self.cap.isOpened():
                self.mode = "camera" if is_cam else "video"
                if is_cam:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps > 1.0:
                    self.src_fps = fps
            else:
                self.cap.release()
                if is_cam:
                    raise ValueError(f"Cannot open camera {self.source}. Check camera permissions, close other camera apps, "
                                     "or choose the correct camera index. Test without a camera using --source demo.")
                raise ValueError(f"Cannot open video: {self.source}. Check the path and codec. "
                                 "On Windows, try a short path with only English letters if the video path is not recognized.")

    def _init_demo(self, words: List[str], arabic: bool = False, bent: bool = False):
        from .evaluation import generate_synthetic_puzzle  # local: fixtures import nothing from here
        self.mode = "demo"
        self._demo_t = 0
        self._demo_paper, _, self._demo_grid_pts = generate_synthetic_puzzle(
            words, n=12, arabic=arabic, bent=bent, seed=42
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.mode == "demo":
            t = self._demo_t
            self._demo_t += 1
            ang = 18.0 * math.sin(t / 55.0)
            sc = 0.46 + 0.07 * math.sin(t / 85.0)
            tilt = 22.0 * abs(math.sin(t / 70.0))
            sx = 65.0 * math.sin(t / 95.0)
            sy = 25.0 * math.cos(t / 75.0)
            from .evaluation import warp_paper_to_scene
            bg, _ = warp_paper_to_scene(
                self._demo_paper, self._demo_grid_pts,
                angle_deg=ang, scale=sc, tilt_deg=tilt, shift_xy=(sx, sy),
            )
            return True, bg

        if self.mode == "image":
            return (self._single_img is not None), (self._single_img.copy() if self._single_img is not None else None)

        if self.mode == "folder":
            if self.idx >= len(self.files):
                if self.loop and self.files:
                    self.idx = 0
                else:
                    return False, None
            path = self.files[self.idx]
            self.idx += 1
            img = read_image(path)
            if img is None:
                raise ValueError(f"Cannot read image: {path}")
            return True, img

        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok and self.mode == "video" and self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            return ok, frame
        return False, None

    def release(self):
        if self.cap is not None:
            self.cap.release()


