"""
YOLOv11 Pose Detection and Multi-Object Tracking.
"""

from typing import Any
from ultralytics import YOLO


class YoloTracker:
    """Unified detector leveraging YOLOv11 Pose for person tracking and skeleton keypoint extraction."""

    def __init__(self, model_path: str, imgsz: int = 320, conf: float = 0.25, device: str = "cpu"):
        self.model = YOLO(model_path, task="pose")
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def detect(self, frame: Any, **kwargs) -> Any:
        return self.track(frame)

    def track(self, frame: Any) -> Any:
        """Runs person tracking with ByteTrack and 17-point keypoint extraction."""
        return self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[0],
            device=self.device,
            verbose=False
        )
