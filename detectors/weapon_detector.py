"""
Weapon and Hazardous Object Detection using YOLOv11.
"""

from typing import Any, List
from ultralytics import YOLO


class WeaponDetector:
    """Detects weapons (e.g. knives) in surveillance frames."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 320,
        conf: float = 0.20,
        device: str = "cpu",
        classes: List[int] = None
    ):
        self.model = YOLO(model_path, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        # COCO Classes: 43 (knife), 76 (scissors), 34 (baseball bat)
        self.classes = classes if classes is not None else [43, 76, 34]

    def detect(self, frame: Any, **kwargs) -> Any:
        return self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            device=self.device,
            verbose=False
        )
