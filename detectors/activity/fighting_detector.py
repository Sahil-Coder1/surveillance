import time
import math
from typing import Dict, List, Tuple, Optional

class FightingDetector:
    """
    Detects potential fighting/struggle between pairs of tracked individuals
    based on bounding box proximity and joint speed/erratic movement.
    """
    def __init__(self, proximity_threshold_ratio: float = 1.2, activity_threshold: float = 0.5):
        # proximity_threshold_ratio: maximum distance as a factor of average body height
        self.proximity_threshold_ratio = proximity_threshold_ratio
        # activity_threshold: minimum scale-invariant velocity sum to count as fight struggle
        self.activity_threshold = activity_threshold
        
        # Keep track of fighting state timers to prevent false alarms
        # pair_key (tuple of sorted track_ids) -> first_detected_time
        self.fight_start_time: Dict[Tuple[int, int], float] = {}

    def detect(
        self, 
        person_tracks: Dict[int, Tuple[int, int, int, int]], 
        velocities: Dict[int, float],
        landmarks_dict: Dict[int, list]
    ) -> List[dict]:
        """
        Detects fights between pairs of people.
        person_tracks: Dict of track_id -> (x1, y1, x2, y2)
        velocities: Dict of track_id -> scale-invariant velocity
        landmarks_dict: Dict of track_id -> normalized pose landmarks
        """
        now = time.time()
        events = []
        track_ids = list(person_tracks.keys())
        n = len(track_ids)

        if n < 2:
            return events

        # Check all unique pairs of tracked people
        for i in range(n):
            for j in range(i + 1, n):
                t1 = track_ids[i]
                t2 = track_ids[j]

                # Bbox info
                bbox1 = person_tracks[t1]
                bbox2 = person_tracks[t2]
                
                h1 = bbox1[3] - bbox1[1]
                h2 = bbox2[3] - bbox2[1]
                avg_height = (h1 + h2) / 2.0
                
                cx1 = (bbox1[0] + bbox1[2]) / 2.0
                cy1 = (bbox1[1] + bbox1[3]) / 2.0
                cx2 = (bbox2[0] + bbox2[2]) / 2.0
                cy2 = (bbox2[1] + bbox2[3]) / 2.0

                dx = cx2 - cx1
                dy = cy2 - cy1
                distance = math.sqrt(dx * dx + dy * dy)

                # Heuristic 1: Proximity check
                is_close = distance < (avg_height * self.proximity_threshold_ratio)

                # Heuristic 2: Struggle check (velocities)
                v1 = velocities.get(t1, 0.0)
                v2 = velocities.get(t2, 0.0)
                velocity_sum = v1 + v2

                # Heuristic 3: Joint erratic movement (variance) if landmarks are present
                has_struggle_pose = False
                if is_close and t1 in landmarks_dict and t2 in landmarks_dict:
                    try:
                        # If their wrists are close and moving (e.g. punches/grabs), or elbows are high
                        # MediaPipe wrist landmarks: LEFT_WRIST = 15, RIGHT_WRIST = 16
                        # If the horizontal distance between wrists is very small, they might be interacting/grabbing.
                        lw1 = landmarks_dict[t1][15]
                        rw1 = landmarks_dict[t1][16]
                        lw2 = landmarks_dict[t2][15]
                        rw2 = landmarks_dict[t2][16]

                        # Check if any wrist of t1 is very close to wrists of t2
                        for w1 in [lw1, rw1]:
                            for w2 in [lw2, rw2]:
                                if abs(w1.x - w2.x) < 0.25 and abs(w1.y - w2.y) < 0.25:
                                    has_struggle_pose = True
                                    break
                    except Exception:
                        pass

                # Core trigger
                if is_close and (velocity_sum > self.activity_threshold or has_struggle_pose):
                    pair_key = (min(t1, t2), max(t1, t2))
                    if pair_key not in self.fight_start_time:
                        self.fight_start_time[pair_key] = now
                    
                    elapsed = now - self.fight_start_time[pair_key]
                    
                    # Require struggle to persist for at least 0.8 seconds to avoid false triggers
                    if elapsed >= 0.8:
                        events.append({
                            "event_type": "Fighting",
                            "track_id": pair_key[0],  # Return first person ID in metadata
                            "confidence": min(0.95, 0.5 + float(velocity_sum / 2.0)),
                            "timestamp": now,
                            "metadata": {
                                "track_ids": list(pair_key),
                                "duration": round(elapsed, 1),
                                "distance_px": round(distance, 1),
                                "velocity_sum": round(velocity_sum, 2)
                            }
                        })
                else:
                    pair_key = (min(t1, t2), max(t1, t2))
                    if pair_key in self.fight_start_time:
                        del self.fight_start_time[pair_key]

        return events

    def clean_inactive_tracks(self, active_track_ids: List[int]):
        """
        Clean up timers for pairs that contain inactive tracks.
        """
        active_set = set(active_track_ids)
        for pair_key in list(self.fight_start_time.keys()):
            if pair_key[0] not in active_set or pair_key[1] not in active_set:
                del self.fight_start_time[pair_key]
