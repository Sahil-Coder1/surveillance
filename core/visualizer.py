"""
HUD & Visual Telemetry Overlay Renderer for Surveillance Streams.
"""

import datetime
from typing import Dict, List, Tuple, Any
import cv2
import numpy as np
from config import UIConfig


class HUDVisualizer:
    """Renders visual overlays, telemetry badges, track indicators, and alert banners."""

    def __init__(self, config: UIConfig):
        self.config = config

        # Color Palette (BGR)
        self.COLOR_ACCENT = (255, 191, 0)
        self.COLOR_SUCCESS = (50, 205, 50)
        self.COLOR_ALERT = (30, 30, 230)
        self.COLOR_WARNING = (0, 165, 255)
        self.COLOR_WHITE = (245, 245, 245)
        self.COLOR_MUTED = (160, 160, 160)

    def draw_corner_rect(self, img: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int], thickness: int = 2, corner_len: int = 15):
        """Draws corner-accented bounding box."""
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

        t = thickness
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, t)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, t)
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, t)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, t)
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, t)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, t)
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
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        for track_id, (x1, y1, x2, y2) in tracks.items():
            identity = identities.get(track_id)
            name = identity["name"] if identity else "Unknown"
            conf = identity.get("confidence_pct", 0) if identity else 0
            pose = pose_states.get(track_id, "Standing")

            is_known = name != "Unknown"
            color = self.COLOR_SUCCESS if is_known else self.COLOR_WARNING
            self.draw_corner_rect(frame, (x1, y1, x2, y2), color)

            tag = f"#{track_id} {name} ({conf}%) | {pose}" if is_known else f"#{track_id} Person | {pose}"
            (tw, th), _ = cv2.getTextSize(tag, font, scale, thickness)
            bx1, by1 = x1, max(0, y1 - th - 10)
            bx2, by2 = min(frame.shape[1], x1 + tw + 10), y1

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
            cv2.putText(frame, tag, (bx1 + 5, by2 - 4), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    def draw_faces(self, frame: np.ndarray, face_detections: List[Dict[str, Any]]):
        """Renders localized face bounding boxes and recognition tags."""
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        for face_info in face_detections:
            x1, y1, x2, y2 = face_info["bbox"]
            name = face_info.get("name", "Unknown")
            conf = face_info.get("conf_pct", 0)

            is_known = name != "Unknown"
            color = self.COLOR_SUCCESS if is_known else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            tag = f"Face: {name} ({conf}%)" if is_known else "Face (Detecting...)"
            (tw, th), _ = cv2.getTextSize(tag, font, scale, 1)

            cv2.rectangle(frame, (x1, y2), (x1 + tw + 6, y2 + th + 6), (0, 0, 0), -1)
            cv2.putText(frame, tag, (x1 + 3, y2 + th + 2), font, scale, color, 1, cv2.LINE_AA)

    def draw_alerts(self, frame: np.ndarray, events: List[Dict[str, Any]]):
        """Renders glowing alert banners and localized bounding box highlights for active anomalies."""
        if not events:
            return

        alert_y = 110
        shown_alerts = set()
        for event in events:
            event_type = event.get("event_type", "Event")
            tid = event.get("track_id", "N/A")
            alert_text = f"ALERT: {event_type.upper()}" + (f" (TARGET #{tid})" if tid != "N/A" else "")

            # If the event has a localized bounding box (e.g. Weapon), highlight it directly on the frame
            bbox = event.get("bbox")
            if bbox is not None:
                bx1, by1, bx2, by2 = bbox
                h, w = frame.shape[:2]
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(w, bx2), min(h, by2)
                # Red tactical bounding box around detected weapon
                self.draw_corner_rect(frame, (bx1, by1, bx2, by2), (0, 0, 255), thickness=3, corner_len=18)
                w_conf = int(round(event.get("confidence", 0.0) * 100))
                w_label = f"⚠️ {event_type.upper()} ({w_conf}%)"
                (ltw, lth), _ = cv2.getTextSize(w_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (bx1, max(0, by1 - lth - 8)), (bx1 + ltw + 8, by1), (0, 0, 220), -1)
                cv2.putText(frame, w_label, (bx1 + 4, max(14, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

            if alert_text in shown_alerts:
                continue
            shown_alerts.add(alert_text)

            overlay = frame.copy()
            cv2.rectangle(overlay, (20, alert_y - 22), (540, alert_y + 12), self.COLOR_ALERT, -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            cv2.rectangle(frame, (20, alert_y - 22), (540, alert_y + 12), (0, 0, 255), 1)
            cv2.circle(frame, (35, alert_y - 5), 5, (255, 255, 255), -1)
            cv2.putText(frame, alert_text, (50, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_WHITE, 2, cv2.LINE_AA)
            alert_y += 42

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        person_count: int,
        face_count: int,
        source_label: str = "",
        is_connected: bool = True,
        is_dropdown_open: bool = False,
        available_cameras: dict = None
    ) -> List[Tuple[int, int, int, int, str]]:
        """Renders top telemetry bar and interactive clickable camera dropdown."""
        _, w = frame.shape[:2]
        clickable_regions = []

        # Top Bar Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 55), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.line(frame, (0, 55), (w, 55), (45, 45, 45), 1)

        # Status Indicator
        status_color = self.COLOR_SUCCESS if is_connected else self.COLOR_ALERT
        status_label = "ONLINE" if is_connected else "OFFLINE"
        cv2.circle(frame, (20, 28), 5, status_color, -1)
        cv2.putText(frame, status_label, (32, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 2, cv2.LINE_AA)

        # Dropdown Button
        btn_x1, btn_y1, btn_x2, btn_y2 = 110, 10, 480, 44
        clickable_regions.append((btn_x1, btn_y1, btn_x2, btn_y2, "toggle_dropdown"))
        btn_bg = (55, 55, 55) if is_dropdown_open else (35, 35, 35)
        btn_border = (255, 191, 0) if is_dropdown_open else (70, 70, 70)
        cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_bg, -1)
        cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_border, 1)

        cam_title = source_label if len(source_label) <= 30 else source_label[:28] + ".."
        arrow = "^" if is_dropdown_open else "v"
        cv2.putText(frame, f"CAM: {cam_title}", (btn_x1 + 10, btn_y1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, arrow, (btn_x2 - 20, btn_y1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 191, 0), 2, cv2.LINE_AA)

        # Metrics & Clock
        cv2.putText(frame, f"FPS: {fps:.1f}", (505, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"PERSONS: {person_count} | FACES: {face_count}", (605, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_ACCENT, 2, cv2.LINE_AA)
        cv2.putText(frame, "[Keys 1-3 | Click 'CAM' Dropdown]", (w - 380, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, datetime.datetime.now().strftime("%H:%M:%S"), (w - 85, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_MUTED, 1, cv2.LINE_AA)

        # Expanded Dropdown Menu
        if is_dropdown_open and available_cameras:
            drop_x1, drop_y1, drop_w, drop_item_h = btn_x1, btn_y2 + 4, 420, 38
            drop_h = (len(available_cameras) + 1) * drop_item_h + 10

            menu_overlay = frame.copy()
            cv2.rectangle(menu_overlay, (drop_x1, drop_y1), (drop_x1 + drop_w, drop_y1 + drop_h), (18, 18, 18), -1)
            cv2.addWeighted(menu_overlay, 0.92, frame, 0.08, 0, frame)
            cv2.rectangle(frame, (drop_x1, drop_y1), (drop_x1 + drop_w, drop_y1 + drop_h), (255, 191, 0), 1)

            curr_y = drop_y1 + 6
            for key, cam_info in available_cameras.items():
                ix1, iy1, ix2, iy2 = drop_x1 + 4, curr_y, drop_x1 + drop_w - 4, curr_y + drop_item_h - 4
                clickable_regions.append((ix1, iy1, ix2, iy2, f"select_{key}"))

                is_active = (cam_info["label"] == source_label)
                item_bg = (45, 45, 45) if is_active else (25, 25, 25)
                text_color = (255, 191, 0) if is_active else self.COLOR_WHITE

                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), item_bg, -1)
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (50, 50, 50), 1)

                label_text = f"[{key}] {cam_info['label']}" + (" (ACTIVE)" if is_active else "")
                cv2.putText(frame, label_text, (ix1 + 10, iy1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA)
                curr_y += drop_item_h

            rx1, ry1, rx2, ry2 = drop_x1 + 4, curr_y, drop_x1 + drop_w - 4, curr_y + drop_item_h - 4
            clickable_regions.append((rx1, ry1, rx2, ry2, "action_rescan"))
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (30, 30, 30), -1)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (80, 80, 80), 1)
            cv2.putText(frame, "[R] Scan Network for New Cameras...", (rx1 + 10, ry1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

        return clickable_regions

    def render(
        self,
        frame: np.ndarray,
        tracks: Dict[int, Tuple[int, int, int, int]],
        face_detections: List[Dict[str, Any]],
        identities: Dict[Any, Dict[str, Any]],
        pose_states: Dict[int, str],
        events: List[Dict[str, Any]],
        fps: float,
        source_label: str = "",
        is_connected: bool = True,
        is_dropdown_open: bool = False,
        available_cameras: dict = None
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, str]]]:
        """Composes full frame with all visual overlays and resizes to target window dimensions."""
        output = frame.copy()
        self.draw_tracks(output, tracks, identities, pose_states)
        self.draw_faces(output, face_detections)

        output = cv2.resize(output, (self.config.window_width, self.config.window_height))
        clickable_regions = self.draw_hud(
            output, fps, len(tracks), len(face_detections),
            source_label, is_connected, is_dropdown_open, available_cameras
        )
        self.draw_alerts(output, events)
        return output, clickable_regions
