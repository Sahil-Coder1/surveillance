"""
Fighting and Aggression Detector using Proximity, Kinetic Energy & Joint Dynamics.
"""

import time
import math
from typing import Dict, List, Tuple, Any
from config import activity_config


class FightingDetector:
    """
    Detects physical confrontations between pairs of individuals based on
    spatial proximity and rapid interaction dynamics.
    """
    def __init__(
        self,
        proximity_ratio: float = activity_config.fight_proximity_ratio,
        activity_threshold: float = activity_config.fight_activity_threshold,
        min_duration_sec: float = activity_config.fight_min_duration_sec
    ):
        self.proximity_ratio = proximity_ratio
        self.activity_threshold = activity_threshold
        self.min_duration_sec = min_duration_sec
        self.fight_start_time: Dict[Tuple[int, int], float] = {}

    def detect(
        self,
        person_tracks: Dict[int, Tuple[int, int, int, int]],
        velocities: Dict[int, float],
        keypoints_dict: Dict[int, Any]
    ) -> List[Dict[str, Any]]:
        now = time.time()
        events = []
        track_ids = list(person_tracks.keys())
        n = len(track_ids)

        if n < 2:
            return events

        for i in range(n):
            for j in range(i + 1, n):
                t1, t2 = track_ids[i], track_ids[j]
                b1, b2 = person_tracks[t1], person_tracks[t2]

                h1 = b1[3] - b1[1]
                h2 = b2[3] - b2[1]
                avg_height = (h1 + h2) / 2.0

                cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
                cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0

                dx, dy = cx2 - cx1, cy2 - cy1
                distance = math.sqrt(dx * dx + dy * dy)

                is_close = distance < (avg_height * self.proximity_ratio)
                v_sum = velocities.get(t1, 0.0) + velocities.get(t2, 0.0)

                has_struggle_pose = False
                if is_close and t1 in keypoints_dict and t2 in keypoints_dict:
                    try:
                        kp1, kp2 = keypoints_dict[t1], keypoints_dict[t2]
                        if len(kp1) >= 17 and len(kp2) >= 17:
                            # Wrists: 9 (Left), 10 (Right)
                            w1_list = [kp1[9], kp1[10]]
                            w2_list = [kp2[9], kp2[10]]
                            inter_dist = avg_height * 0.25

                            for w1 in w1_list:
                                for w2 in w2_list:
                                    dist_w = math.hypot(w1[0] - w2[0], w1[1] - w2[1])
                                    if dist_w < inter_dist:
                                        has_struggle_pose = True
                                        break
                    except Exception:
                        pass

                pair_key = (min(t1, t2), max(t1, t2))
                if is_close and (v_sum > self.activity_threshold or has_struggle_pose):
                    if pair_key not in self.fight_start_time:
                        self.fight_start_time[pair_key] = now

                    elapsed = now - self.fight_start_time[pair_key]
                    if elapsed >= self.min_duration_sec:
                        events.append({
                            "event_type": "Fighting",
                            "track_id": pair_key[0],
                            "confidence": min(0.95, 0.5 + float(v_sum / 2.0)),
                            "timestamp": now,
                            "metadata": {
                                "involved_tracks": list(pair_key),
                                "duration": round(elapsed, 1),
                                "distance_px": round(distance, 1)
                            }
                        })
                else:
                    if pair_key in self.fight_start_time:
                        del self.fight_start_time[pair_key]

        return events

    def clean_inactive_tracks(self, active_track_ids: List[int]):
        active_set = set(active_track_ids)
        for pair in list(self.fight_start_time.keys()):
            if pair[0] not in active_set or pair[1] not in active_set:
                del self.fight_start_time[pair]
