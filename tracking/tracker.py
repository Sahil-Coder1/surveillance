"""
Identity Tracking, Cache Manager, and Spatial IoF Association.
"""

import time
from typing import Dict, Optional, Tuple, List, Any


class TrackManager:
    """
    Manages active person tracks, matches detected faces to person bounding boxes via IoF,
    and caches recognized identities with intelligent recognition throttling.
    """
    def __init__(self, throttle_unknown_sec: float = 0.5, throttle_known_sec: float = 2.5):
        self.throttle_unknown_sec = throttle_unknown_sec
        self.throttle_known_sec = throttle_known_sec

        # Maps track_id -> { "name": str, "confidence_pct": int, "is_recognized": bool, "attempts": int }
        self.active_tracks: Dict[Any, Dict[str, Any]] = {}
        self.last_attempt_time: Dict[Any, float] = {}

    def get_identity(self, track_id: Any) -> Optional[Dict[str, Any]]:
        """Returns cached identity profile for a given track ID."""
        return self.active_tracks.get(track_id)

    def cache_identity(self, track_id: Any, name: str, confidence_pct: int, is_recognized: bool):
        """Updates or registers identity record for track ID."""
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {
                "name": "Unknown",
                "confidence_pct": 0,
                "is_recognized": False,
                "attempts": 0
            }

        if is_recognized and name != "Unknown":
            prev_name = self.active_tracks[track_id].get("name", "Unknown")
            if prev_name == name:
                prev_conf = self.active_tracks[track_id].get("confidence_pct", 0)
                confidence_pct = max(prev_conf, confidence_pct)
            self.active_tracks[track_id]["name"] = name
            self.active_tracks[track_id]["confidence_pct"] = confidence_pct
            self.active_tracks[track_id]["is_recognized"] = True
        elif not self.active_tracks[track_id].get("is_recognized", False):
            self.active_tracks[track_id]["name"] = name
            self.active_tracks[track_id]["confidence_pct"] = confidence_pct

    def increment_attempts(self, track_id: Any):
        """Records an asynchronous recognition job dispatch."""
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {
                "name": "Unknown",
                "confidence_pct": 0,
                "is_recognized": False,
                "attempts": 0
            }
        self.active_tracks[track_id]["attempts"] += 1
        self.last_attempt_time[track_id] = time.time()

    def should_recognize(self, track_id: Any) -> bool:
        """Throttles recognition queries based on whether the track is already recognized."""
        if track_id not in self.active_tracks:
            return True

        is_recognized = self.active_tracks[track_id].get("is_recognized", False)
        threshold = self.throttle_known_sec if is_recognized else self.throttle_unknown_sec

        now = time.time()
        last_time = self.last_attempt_time.get(track_id, 0.0)
        return (now - last_time) >= threshold

    @staticmethod
    def match_face_to_track(
        face_bbox: Tuple[int, int, int, int],
        person_tracks: Dict[int, Tuple[int, int, int, int]],
        min_overlap: float = 0.20
    ) -> Optional[int]:
        """
        Associates a face detection with its corresponding person track bounding box
        using face center containment and Intersection-over-Face (IoF).
        """
        fx1, fy1, fx2, fy2 = face_bbox
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0
        face_area = (fx2 - fx1) * (fy2 - fy1)
        if face_area <= 0:
            return None

        best_track_id = None
        best_overlap = 0.0

        for track_id, (px1, py1, px2, py2) in person_tracks.items():
            # Check 1: Face center is directly inside the person bounding box
            if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                return track_id

            # Check 2: Intersection over Face Area
            ix1 = max(fx1, px1)
            iy1 = max(fy1, py1)
            ix2 = min(fx2, px2)
            iy2 = min(fy2, py2)

            if ix2 > ix1 and iy2 > iy1:
                inter_area = (ix2 - ix1) * (iy2 - iy1)
                overlap = inter_area / face_area
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_track_id = track_id

        if best_overlap >= min_overlap:
            return best_track_id
        return None

    def update_tracks(self, current_track_ids: List[Any]):
        """Prunes track caches for individuals who have left the frame."""
        active_set = set(current_track_ids)
        for track_id in list(self.active_tracks.keys()):
            if track_id not in active_set:
                del self.active_tracks[track_id]
        for track_id in list(self.last_attempt_time.keys()):
            if track_id not in active_set:
                del self.last_attempt_time[track_id]
