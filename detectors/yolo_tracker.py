"""
YOLOv11 Pose Detection and Multi-Object Tracking.
"""

import time
from typing import Optional, Any
from ultralytics import YOLO
from detectors.base import BaseDetector


class YoloTracker(BaseDetector):
    """
    Unified detector leveraging YOLOv11 Pose to track persons and extract
    17-point COCO pose keypoints in a single forward pass.
    """
    def __init__(
        self,
        model_path: str,
        imgsz: int = 320,
        conf: float = 0.25,
        device: str = "cpu"
    ):
        self.model = YOLO(model_path, task="pose")
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.inference_ms: float = 0.0

    def detect(self, frame: Any, **kwargs) -> Any:
        return self.track(frame)

    def track(self, frame: Any) -> Any:
        """Runs tracking with ByteTrack and keypoint extraction."""
        start = time.perf_counter()
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[0],
            device=self.device,
            verbose=False
        )
        self.inference_ms = (time.perf_counter() - start) * 1000
        return results
