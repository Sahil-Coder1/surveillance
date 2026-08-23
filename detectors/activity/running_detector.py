import time
import math
from typing import Dict, List, Tuple, Optional

class RunningDetector:
    """
    Detects if a tracked person is running based on their scale-invariant velocity
    (body heights per second) over a rolling frame window.
    """
    def __init__(self, run_threshold: float = 0.85, walk_threshold: float = 0.15, max_history_len: int = 15):
        # Scale-invariant thresholds in body heights per second
        self.run_threshold = run_threshold
        self.walk_threshold = walk_threshold
        self.max_history_len = max_history_len
        
        # Maps track_id -> list of (center_x, center_y, body_height, timestamp)
        self.track_history: Dict[int, List[Tuple[float, float, float, float]]] = {}

    def get_velocity(self, track_id: int) -> float:
        """
        Returns the scale-invariant velocity (body heights per second) for a track ID.
        """
        history = self.track_history.get(track_id, [])
        if len(history) < 5:
            return 0.0

        # Calculate speed over the span of the history window
        start_pt = history[0]
        end_pt = history[-1]
        
        dx = end_pt[0] - start_pt[0]
        dy = end_pt[1] - start_pt[1]
        dt = end_pt[3] - start_pt[3]
        
        if dt <= 0.05: # Prevent division by zero or tiny time intervals
            return 0.0
            
        pixel_distance = math.sqrt(dx * dx + dy * dy)
        speed_px_per_sec = pixel_distance / dt
        
        # Normalize by average body height in the window to make it scale-invariant
        avg_body_height = sum(pt[2] for pt in history) / len(history)
        if avg_body_height <= 0:
            return 0.0
            
        velocity_body_heights_per_sec = speed_px_per_sec / avg_body_height
        return velocity_body_heights_per_sec

    def detect(self, bbox, track_id: int) -> Optional[dict]:
        """
        Updates the track history and returns a Running event if velocity exceeds the running threshold.
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        body_height = y2 - y1
        now = time.time()

        if track_id not in self.track_history:
            self.track_history[track_id] = []
            
        self.track_history[track_id].append((cx, cy, body_height, now))

        # Maintain rolling window size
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
        """
        Remove histories of tracks that are no longer active.
        """
        for tid in list(self.track_history.keys()):
            if tid not in active_track_ids:
                del self.track_history[tid]
