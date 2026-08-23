import time
from typing import Dict, Optional, Tuple, List

class TrackManager:
    """
    Manages human track states, maps face detections to person tracks,
    and caches face recognition results to avoid redundant processing.
    """
    def __init__(self, max_recognition_attempts: int = 8):
        # Maps track_id -> {
        #    "name": str,
        #    "confidence_pct": int,
        #    "recognition_attempts": int,
        #    "is_recognized": bool
        # }
        self.active_tracks: Dict[int, dict] = {}
        self.max_recognition_attempts = max_recognition_attempts
        self.last_attempt_time: Dict[int, float] = {}

    def get_identity(self, track_id: int) -> Optional[dict]:
        """
        Retrieve the cached identity of a track ID.
        """
        return self.active_tracks.get(track_id)

    def cache_identity(self, track_id: int, name: str, confidence_pct: int, is_recognized: bool):
        """
        Cache/update the recognized identity for a track ID.
        """
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {
                "name": "Unknown",
                "confidence_pct": 0,
                "recognition_attempts": 0,
                "is_recognized": False
            }
        
        self.active_tracks[track_id]["name"] = name
        self.active_tracks[track_id]["confidence_pct"] = confidence_pct
        self.active_tracks[track_id]["is_recognized"] = is_recognized
        if is_recognized or name != "Unknown":
            # If recognized or explicitly not Unknown, mark as recognized
            self.active_tracks[track_id]["is_recognized"] = True

    def increment_attempts(self, track_id: int):
        """
        Increment the face recognition attempt count for a track ID.
        """
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {
                "name": "Unknown",
                "confidence_pct": 0,
                "recognition_attempts": 0,
                "is_recognized": False
            }
        self.active_tracks[track_id]["recognition_attempts"] += 1
        self.last_attempt_time[track_id] = time.time()

    def should_recognize(self, track_id: int) -> bool:
        """
        Check if we should attempt face recognition for this track ID.
        We should only run recognition if:
        1. We don't have this track in cache yet.
        2. Or enough time has passed based on their state:
           - Unknown: try every 0.5 seconds
           - Recognized: try every 2.5 seconds
        """
        if track_id not in self.active_tracks:
            return True
        
        is_recognized = self.active_tracks[track_id].get("is_recognized", False)
        delay_threshold = 2.5 if is_recognized else 0.5
        
        now = time.time()
        last_time = self.last_attempt_time.get(track_id, 0.0)
        
        if now - last_time < delay_threshold:
            return False

        return True

    def match_face_to_track(
        self, 
        face_bbox: Tuple[int, int, int, int], 
        person_tracks: Dict[int, Tuple[int, int, int, int]]
    ) -> Optional[int]:
        """
        Matches a face bounding box to a person track using Intersection over Face Area (IoF).
        """
        fx1, fy1, fx2, fy2 = face_bbox
        face_area = (fx2 - fx1) * (fy2 - fy1)
        if face_area <= 0:
            return None

        best_track_id = None
        best_overlap = 0.0

        for track_id, p_bbox in person_tracks.items():
            px1, py1, px2, py2 = p_bbox
            # Calculate intersection
            ix1 = max(fx1, px1)
            iy1 = max(fy1, py1)
            ix2 = min(fx2, px2)
            iy2 = min(fy2, py2)

            if ix2 > ix1 and iy2 > iy1:
                intersection_area = (ix2 - ix1) * (iy2 - iy1)
                overlap = intersection_area / face_area
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_track_id = track_id

        # Face must be at least 50% inside the person box
        if best_overlap >= 0.5:
            return best_track_id
        return None

    def update_tracks(self, current_track_ids: List[int]):
        """
        Clean up track cache for tracks that are no longer active in the frame.
        """
        track_ids_to_remove = []
        for track_id in list(self.active_tracks.keys()):
            if track_id not in current_track_ids:
                track_ids_to_remove.append(track_id)
        
        for track_id in track_ids_to_remove:
            del self.active_tracks[track_id]
