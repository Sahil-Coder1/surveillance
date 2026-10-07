"""
Fall and Collapse Event Detector using Bounding Box Aspect Ratio & Skeleton Geometry.
"""

import time
from typing import Dict, Optional, Any
from config import activity_config


class FallDetector:
    """
    Detects if a person has collapsed or fallen based on horizontal bbox flattening
    and shoulder-to-ankle vertical span compression.
    """
    def __init__(
        self,
        aspect_ratio_threshold: float = activity_config.fall_aspect_ratio_threshold,
        vertical_span_threshold: float = activity_config.fall_vertical_span_threshold,
        min_duration_sec: float = activity_config.fall_min_duration_sec
    ):
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.vertical_span_threshold = vertical_span_threshold
        self.min_duration_sec = min_duration_sec
        self.fall_start_time: Dict[int, float] = {}

    def detect(self, keypoints: Any, bbox: tuple, track_id: int) -> Optional[Dict[str, Any]]:
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return None

        aspect_ratio = height / width
        is_horizontal_box = aspect_ratio < self.aspect_ratio_threshold

        is_lying_pose = False
        if keypoints is not None and len(keypoints) >= 17:
            try:
                l_shoulder, r_shoulder = keypoints[5], keypoints[6]
                l_ankle, r_ankle = keypoints[15], keypoints[16]

                # Check confidence validity if 3-dim keypoints
                if len(l_shoulder) == 3:
                    valid = all(kp[2] > 0.4 for kp in [l_shoulder, r_shoulder, l_ankle, r_ankle])
                else:
                    valid = all(kp[0] > 0 and kp[1] > 0 for kp in [l_shoulder, r_shoulder, l_ankle, r_ankle])

                if valid:
                    shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2.0
                    ankle_y = (l_ankle[1] + r_ankle[1]) / 2.0
                    vertical_span = abs(ankle_y - shoulder_y) / height

                    shoulder_x = (l_shoulder[0] + r_shoulder[0]) / 2.0
                    ankle_x = (l_ankle[0] + r_ankle[0]) / 2.0
                    horizontal_span = abs(ankle_x - shoulder_x) / width

                    if vertical_span < self.vertical_span_threshold and horizontal_span > 0.3:
                        is_lying_pose = True
            except Exception:
                pass

        if is_horizontal_box or is_lying_pose:
            now = time.time()
            if track_id not in self.fall_start_time:
                self.fall_start_time[track_id] = now

            elapsed = now - self.fall_start_time[track_id]
            if elapsed >= self.min_duration_sec:
                return {
                    "event_type": "Fall",
                    "track_id": track_id,
                    "confidence": 0.90 if (is_lying_pose and is_horizontal_box) else 0.65,
                    "timestamp": now,
                    "metadata": {
                        "aspect_ratio": round(aspect_ratio, 2),
                        "duration": round(elapsed, 1)
                    }
                }
        else:
            if track_id in self.fall_start_time:
                del self.fall_start_time[track_id]

        return None

    def clean_inactive_tracks(self, active_track_ids: list):
        active_set = set(active_track_ids)
        for tid in list(self.fall_start_time.keys()):
            if tid not in active_set:
                del self.fall_start_time[tid]
