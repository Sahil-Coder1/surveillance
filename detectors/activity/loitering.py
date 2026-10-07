"""
Spatial Loitering and Dwell-Time Detector.
"""

import time
import math
from typing import Dict, Optional, Any, List
from config import activity_config


class LoiteringDetector:
    """
    Detects individuals remaining stationary within a radius for an extended duration.
    """
    def __init__(
        self,
        time_limit_sec: float = activity_config.loiter_time_limit_sec,
        radius_px: float = activity_config.loiter_radius_px
    ):
        self.time_limit_sec = time_limit_sec
        self.radius_px = radius_px
        self.track_anchors: Dict[int, Dict[str, float]] = {}

    def detect(self, bbox: tuple, track_id: int) -> Optional[Dict[str, Any]]:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        now = time.time()

        if track_id not in self.track_anchors:
            self.track_anchors[track_id] = {
                "start_time": now,
                "base_x": cx,
                "base_y": cy,
                "last_alert": 0.0
            }
            return None

        anchor = self.track_anchors[track_id]
        dist = math.hypot(cx - anchor["base_x"], cy - anchor["base_y"])

        # Reset anchor if target moved out of radius
        if dist > self.radius_px:
            self.track_anchors[track_id] = {
                "start_time": now,
                "base_x": cx,
                "base_y": cy,
                "last_alert": 0.0
            }
            return None

        duration = now - anchor["start_time"]
        if duration >= self.time_limit_sec:
            # Throttle alerts every 5 seconds
            if now - anchor["last_alert"] >= 5.0:
                self.track_anchors[track_id]["last_alert"] = now
                return {
                    "event_type": "Loitering",
                    "track_id": track_id,
                    "confidence": min(1.0, float(duration / (self.time_limit_sec * 1.5))),
                    "timestamp": now,
                    "metadata": {
                        "duration_sec": round(duration, 1),
                        "radius_px": round(dist, 1)
                    }
                }

        return None

    def clean_inactive_tracks(self, active_track_ids: List[int]):
        active_set = set(active_track_ids)
        for tid in list(self.track_anchors.keys()):
            if tid not in active_set:
                del self.track_anchors[tid]
