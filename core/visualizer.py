"""
High-Performance HUD & Visual Telemetry Renderer for Surveillance Streams.
"""

import datetime
from typing import Dict, List, Tuple, Any, Optional
import cv2
import numpy as np
from config import UIConfig


class HUDVisualizer:
    """
    Renders high-grade visual overlays, telemetry badges, track indicators,
    and alert banners directly on frames.
    """
    def __init__(self, config: UIConfig):
        self.config = config

        # Color Palette (BGR)
        self.COLOR_ACCENT = (255, 191, 0)      # Deep Cyan / Amber
        self.COLOR_SUCCESS = (50, 205, 50)     # Lime Green
        self.COLOR_ALERT = (30, 30, 230)       # Vivid Red
        self.COLOR_WARNING = (0, 165, 255)     # Orange
        self.COLOR_FACE = (255, 200, 0)        # Gold Cyan
        self.COLOR_WHITE = (245, 245, 245)
        self.COLOR_MUTED = (160, 160, 160)

    def draw_corner_rect(self, img: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int], thickness: int = 2, corner_len: int = 15):
        """Draws modern corner-accented bounding box."""
        x1, y1, x2, y2 = bbox
        # Main box outline (thin)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

        # Corners (thicker)
        t = thickness
        # Top-left
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, t)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, t)
        # Top-right
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, t)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, t)
        # Bottom-left
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, t)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, t)
        # Bottom-right
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, t)
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, t)

    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: Dict[int, Tuple[int, int, int, int]],
        identities: Dict[Any, Dict[str, Any]],
        pose_states: Dict[int, str]
    ):
        """Renders person bounding boxes, identities, and posture badges."""
        for track_id, (x1, y1, x2, y2) in tracks.items():
            identity = identities.get(track_id)
            name = identity["name"] if identity else "Unknown"
            conf = identity.get("confidence_pct", 0) if identity else 0
            pose = pose_states.get(track_id, "Standing")

            is_known = name != "Unknown"
            color = self.COLOR_SUCCESS if is_known else self.COLOR_WARNING

            # Draw tactical corner rectangle
            self.draw_corner_rect(frame, (x1, y1, x2, y2), color)

            # Label text
            if is_known:
                tag = f"#{track_id} {name} ({conf}%) | {pose}"
            else:
                tag = f"#{track_id} Person | {pose}"

            # Badge background
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            thickness = 1
            (tw, th), _ = cv2.getTextSize(tag, font, scale, thickness)
            
            bx1 = x1
            by1 = max(0, y1 - th - 10)
            bx2 = min(frame.shape[1], x1 + tw + 10)
            by2 = y1

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
            cv2.putText(frame, tag, (bx1 + 5, by2 - 4), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    def draw_faces(self, frame: np.ndarray, face_detections: List[Dict[str, Any]]):
        """Renders localized face bounding boxes and recognition tags."""
        for face_info in face_detections:
            x1, y1, x2, y2 = face_info["bbox"]
            name = face_info.get("name", "Unknown")
            conf = face_info.get("conf_pct", 0)

            is_known = name != "Unknown"
            color = self.COLOR_SUCCESS if is_known else (0, 255, 255)

            # Face box outline
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            tag = f"Face: {name} ({conf}%)" if is_known else "Face (Detecting...)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            (tw, th), _ = cv2.getTextSize(tag, font, scale, 1)

            cv2.rectangle(frame, (x1, y2), (x1 + tw + 6, y2 + th + 6), (0, 0, 0), -1)
            cv2.putText(frame, tag, (x1 + 3, y2 + th + 2), font, scale, color, 1, cv2.LINE_AA)

    def draw_alerts(self, frame: np.ndarray, events: List[Dict[str, Any]]):
        """Renders glowing translucent alert banners for active anomalies."""
        if not events:
            return

        alert_y = 110
        shown_alerts = set()

        for event in events:
            event_type = event.get("event_type", "Event")
            tid = event.get("track_id", "N/A")
            alert_text = f"ALERT: {event_type.upper()}"
            if tid != "N/A":
                alert_text += f" (TARGET #{tid})"

            if alert_text in shown_alerts:
                continue
            shown_alerts.add(alert_text)

            # Draw alert container banner
            overlay = frame.copy()
            cv2.rectangle(overlay, (20, alert_y - 22), (540, alert_y + 12), self.COLOR_ALERT, -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            # Draw glowing border & alert text
            cv2.rectangle(frame, (20, alert_y - 22), (540, alert_y + 12), (0, 0, 255), 1)
            cv2.circle(frame, (35, alert_y - 5), 5, (255, 255, 255), -1)
            cv2.putText(frame, alert_text, (50, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_WHITE, 2, cv2.LINE_AA)

            alert_y += 42

    def draw_hud(self, frame: np.ndarray, fps: float, person_count: int, face_count: int, is_connected: bool = True):
        """Renders top telemetry bar with status pill, clock, FPS, and person counters."""
        h, w = frame.shape[:2]

        # Top Bar Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 55), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.line(frame, (0, 55), (w, 55), (40, 40, 40), 1)

        # Status Pill
        status_color = self.COLOR_SUCCESS if is_connected else self.COLOR_ALERT
        status_label = "STREAM ONLINE" if is_connected else "STREAM OFFLINE"
        cv2.circle(frame, (25, 28), 6, status_color, -1)
        cv2.putText(frame, status_label, (42, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2, cv2.LINE_AA)

        # Metrics
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (240, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.COLOR_WHITE, 1, cv2.LINE_AA)

        persons_text = f"PERSONS: {person_count} | FACES: {face_count}"
        cv2.putText(frame, persons_text, (370, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.COLOR_ACCENT, 2, cv2.LINE_AA)

        # Timestamp
        now_str = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, now_str, (w - 230, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_MUTED, 1, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        tracks: Dict[int, Tuple[int, int, int, int]],
        face_detections: List[Dict[str, Any]],
        identities: Dict[Any, Dict[str, Any]],
        pose_states: Dict[int, str],
        events: List[Dict[str, Any]],
        fps: float,
        is_connected: bool = True
    ) -> np.ndarray:
        """Composes full frame with all visual overlays and resizes to target window dimensions."""
        output = frame.copy()

        self.draw_tracks(output, tracks, identities, pose_states)
        self.draw_faces(output, face_detections)

        output = cv2.resize(output, (self.config.window_width, self.config.window_height))
        self.draw_hud(output, fps, len(tracks), len(face_detections), is_connected)
        self.draw_alerts(output, events)

        return output
