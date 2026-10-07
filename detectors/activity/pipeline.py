"""
Unified Activity Analytics Pipeline.
Orchestrates Fall, Fighting, Loitering, Running, and Posture State detectors.
"""

from typing import Dict, List, Tuple, Any
import numpy as np

from detectors.activity.running import RunningDetector
from detectors.activity.loitering import LoiteringDetector
from detectors.activity.pose_state import PoseStateDetector
from detectors.activity.fighting import FightingDetector
from detectors.activity.fall import FallDetector


class ActivityPipeline:
    """
    Composite analyzer executing all behavioral detection rules over active person tracks.
    """
    def __init__(self):
        self.running_detector = RunningDetector()
        self.loitering_detector = LoiteringDetector()
        self.pose_detector = PoseStateDetector()
        self.fighting_detector = FightingDetector()
        self.fall_detector = FallDetector()

    def process(
        self,
        person_tracks: Dict[int, Tuple[int, int, int, int]],
        keypoints_dict: Dict[int, np.ndarray]
    ) -> Tuple[Dict[int, str], List[Dict[str, Any]]]:
        """
        Evaluates active person tracks and skeletons against all activity heuristics.
        Returns:
            (pose_states, active_events)
        """
        active_events = []
        pose_states = {}
        velocities = {}
        current_track_ids = list(person_tracks.keys())

        # 1. Per-person metrics (Velocity, Posture, Running, Loitering, Fall)
        for tid, bbox in person_tracks.items():
            kp = keypoints_dict.get(tid)

            # Running
            run_event = self.running_detector.detect(bbox, tid)
            if run_event:
                active_events.append(run_event)

            v = self.running_detector.get_velocity(tid)
            velocities[tid] = v

            # Posture state
            pose_states[tid] = self.pose_detector.detect_state(kp, v)

            # Loitering
            loiter_event = self.loitering_detector.detect(bbox, tid)
            if loiter_event:
                active_events.append(loiter_event)

            # Fall
            fall_event = self.fall_detector.detect(kp, bbox, tid)
            if fall_event:
                active_events.append(fall_event)

        # 2. Multi-person interaction (Fighting)
        fight_events = self.fighting_detector.detect(person_tracks, velocities, keypoints_dict)
        active_events.extend(fight_events)

        # 3. Clean up inactive history
        self.running_detector.clean_inactive_tracks(current_track_ids)
        self.loitering_detector.clean_inactive_tracks(current_track_ids)
        self.fighting_detector.clean_inactive_tracks(current_track_ids)
        self.fall_detector.clean_inactive_tracks(current_track_ids)

        return pose_states, active_events
