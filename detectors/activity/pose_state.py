"""
Human Posture and Locomotion State Classifier (Sitting, Standing, Walking, Running).
"""

import math
from typing import Any
from config import activity_config


class PoseStateDetector:
    """
    Classifies posture and movement states using joint angle kinematics and velocity.
    """
    def __init__(
        self,
        walk_threshold: float = activity_config.walk_velocity_threshold,
        run_threshold: float = activity_config.run_velocity_threshold
    ):
        self.walk_threshold = walk_threshold
        self.run_threshold = run_threshold

    @staticmethod
    def calculate_angle(p1, p2, p3) -> float:
        """Calculates inner angle at vertex p2 in degrees."""
        x1, y1 = p1[0] - p2[0], p1[1] - p2[1]
        x2, y2 = p3[0] - p2[0], p3[1] - p2[1]

        dot = x1 * x2 + y1 * y2
        m1 = math.hypot(x1, y1)
        m2 = math.hypot(x2, y2)

        if m1 == 0 or m2 == 0:
            return 180.0

        cos_t = max(-1.0, min(1.0, dot / (m1 * m2)))
        return math.degrees(math.acos(cos_t))

    def detect_state(self, keypoints: Any, velocity: float) -> str:
        speed_state = "Standing"
        if velocity > self.run_threshold:
            speed_state = "Running"
        elif velocity > self.walk_threshold:
            speed_state = "Walking"

        if keypoints is None or len(keypoints) < 17:
            return speed_state

        try:
            # 5, 6: Shoulders; 11, 12: Hips; 13, 14: Knees; 15, 16: Ankles
            if len(keypoints[5]) == 3:
                left_conf = (keypoints[5][2] + keypoints[11][2] + keypoints[13][2]) / 3.0
                right_conf = (keypoints[6][2] + keypoints[12][2] + keypoints[14][2]) / 3.0
            else:
                left_conf, right_conf = 1.0, 1.0

            if left_conf >= right_conf:
                shoulder, hip, knee, ankle = keypoints[5], keypoints[11], keypoints[13], keypoints[15]
            else:
                shoulder, hip, knee, ankle = keypoints[6], keypoints[12], keypoints[14], keypoints[16]

            hip_angle = self.calculate_angle(shoulder, hip, knee)
            knee_angle = self.calculate_angle(hip, knee, ankle)

            # Sitting detection heuristic
            if (65.0 < hip_angle < 130.0) and (knee_angle < 145.0):
                return "Sitting"
        except Exception:
            pass

        return speed_state
