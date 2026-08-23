import time
import math
from typing import Dict, Tuple, List, Optional

class LoiteringDetector:
    """
    Detects if a tracked person is loitering (staying in a small area for too long).
    """
    def __init__(self, time_limit_seconds: float = 10.0, radius_threshold_px: float = 75.0):
        self.time_limit_seconds = time_limit_seconds
        self.radius_threshold_px = radius_threshold_px
        
        # Maps track_id -> {
        #    "start_time": float,
        #    "base_x": float,
        #    "base_y": float,
        #    "last_alert_time": float
        # }
        self.track_anchors: Dict[int, dict] = {}

    def detect(self, bbox, track_id: int) -> Optional[dict]:
        """
        Detects if a person is loitering.
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        now = time.time()

        if track_id not in self.track_anchors:
            self.track_anchors[track_id] = {
                "start_time": now,
                "base_x": cx,
                "base_y": cy,
                "last_alert_time": 0.0
            }
            return None

        anchor = self.track_anchors[track_id]
        dx = cx - anchor["base_x"]
        dy = cy - anchor["base_y"]
        distance = math.sqrt(dx * dx + dy * dy)

        if distance > self.radius_threshold_px:
            # The person moved out of the loitering area. Reset their anchor.
            self.track_anchors[track_id] = {
                "start_time": now,
                "base_x": cx,
                "base_y": cy,
                "last_alert_time": 0.0
            }
            return None

        duration = now - anchor["start_time"]
        if duration >= self.time_limit_seconds:
            # Trigger alert at most once every 5 seconds to avoid spamming
            if now - anchor["last_alert_time"] >= 5.0:
                self.track_anchors[track_id]["last_alert_time"] = now
                return {
                    "event_type": "Loitering",
                    "track_id": track_id,
                    "confidence": min(1.0, float(duration / (self.time_limit_seconds * 2))),
                    "timestamp": now,
                    "metadata": {
                        "duration_seconds": round(duration, 1),
                        "radius_px": round(distance, 1)
                    }
                }
                
        return None

    def clean_inactive_tracks(self, active_track_ids: List[int]):
        """
        Remove histories of tracks that are no longer active.
        """
        for tid in list(self.track_anchors.keys()):
            if tid not in active_track_ids:
                del self.track_anchors[tid]
