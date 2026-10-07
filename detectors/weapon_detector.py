"""
Weapon and Hazardous Object Detection using YOLOv11.
"""

from typing import Any, List
from ultralytics import YOLO
from detectors.base import BaseDetector


class WeaponDetector(BaseDetector):
    """
    Detects weapons (e.g. knives) in surveillance frames.
    """
    def __init__(
        self,
        model_path: str,
        imgsz: int = 320,
        conf: float = 0.40,
        device: str = "cpu",
        classes: List[int] = None
    ):
        self.model = YOLO(model_path, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.classes = classes if classes is not None else [43]

    def detect(self, frame: Any, **kwargs) -> Any:
        return self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            device=self.device,
            verbose=False
        )
