"""
Scale-Invariant Velocity and Running Event Detector.
"""

import time
import math
from typing import Dict, List, Tuple, Optional, Any
from config import activity_config


class RunningDetector:
    """
    Computes scale-invariant speed (body heights / sec) over rolling time windows.
    """
    def __init__(
        self,
        run_threshold: float = activity_config.run_velocity_threshold,
        walk_threshold: float = activity_config.walk_velocity_threshold,
        max_history_len: int = activity_config.velocity_window_len
    ):
        self.run_threshold = run_threshold
        self.walk_threshold = walk_threshold
        self.max_history_len = max_history_len
        # track_id -> [(cx, cy, height, timestamp)]
        self.track_history: Dict[int, List[Tuple[float, float, float, float]]] = {}

    def get_velocity(self, track_id: int) -> float:
        """Calculates speed normalized by bounding box height."""
        history = self.track_history.get(track_id, [])
        if len(history) < 5:
            return 0.0

        start_pt, end_pt = history[0], history[-1]
        dt = end_pt[3] - start_pt[3]
        if dt <= 0.05:
            return 0.0

        dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
        speed_px = dist / dt

        avg_height = sum(p[2] for p in history) / len(history)
        if avg_height <= 0:
            return 0.0

        return speed_px / avg_height

    def detect(self, bbox: tuple, track_id: int) -> Optional[Dict[str, Any]]:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        height = y2 - y1
        now = time.time()

        if track_id not in self.track_history:
            self.track_history[track_id] = []

        self.track_history[track_id].append((cx, cy, height, now))
        if len(self.track_history[track_id]) > self.max_history_len:
            self.track_history[track_id].pop(0)

        velocity = self.get_velocity(track_id)
        if velocity > self.run_threshold:
            return {
                "event_type": "Running",
                "track_id": track_id,
                "confidence": min(1.0, float(velocity / 1.5)),
                "timestamp": now,
                "metadata": {
                    "velocity_heights_per_sec": round(velocity, 2)
                }
            }

        return None

    def clean_inactive_tracks(self, active_track_ids: List[int]):
        active_set = set(active_track_ids)
        for tid in list(self.track_history.keys()):
            if tid not in active_set:
                del self.track_history[tid]
