"""
Smart Campus Surveillance System
Main Entry Point with Interactive GUI Dropdown & Live Camera Switcher
"""

import sys
import time
import argparse
import logging
import cv2

from config import camera_config, ui_config
from core.camera import Camera
from core.state import AIState
from core.engine import SurveillanceEngine
from core.visualizer import HUDVisualizer
from core.discovery import discover_all_cameras

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("Surveillance.Main")

# Global UI Interaction State for OpenCV Mouse Callback
ui_state = {
    "is_dropdown_open": False,
    "clickable_regions": [],
    "switch_requested_key": None,
    "rescan_requested": False
}


def on_mouse_click(event, x, y, flags, param):
    """Handles mouse click interactions for on-screen camera dropdown."""
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_action = None
        for (rx1, ry1, rx2, ry2, action) in ui_state["clickable_regions"]:
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                clicked_action = action
                break

        if clicked_action == "toggle_dropdown":
            ui_state["is_dropdown_open"] = not ui_state["is_dropdown_open"]
        elif clicked_action == "action_rescan":
            ui_state["rescan_requested"] = True
            ui_state["is_dropdown_open"] = False
        elif clicked_action and clicked_action.startswith("select_"):
            key = clicked_action.split("_")[1]
            ui_state["switch_requested_key"] = key
            ui_state["is_dropdown_open"] = False
        else:
            # Clicked outside of dropdown: close it
            ui_state["is_dropdown_open"] = False


def main():
    parser = argparse.ArgumentParser(description="Smart Campus Surveillance AI Engine")
    parser.add_argument("-c", "--camera", type=str, help="Camera source ('webcam', 'main', 'sub', 0, or RTSP URL)")
    parser.add_argument("-s", "--select", action="store_true", help="Launch interactive camera selector")
    parser.add_argument("--scan", action="store_true", help="Scan network on startup")
    args = parser.parse_args()

    # Discover Initial Available Cameras
    logger.info("Discovering local and network cameras...")
    discovered_sources = discover_all_cameras()
    if not discovered_sources:
        discovered_sources = camera_config.get_available_sources()

    # Determine Initial Camera
    current_key = "2" if "2" in discovered_sources else "1"
    if args.camera:
        val = args.camera.lower()
        if val in ["1", "webcam", "local"]:
            current_key = "1"
        elif val in ["2", "main", "rtsp-main", "hd"]:
            current_key = "2"
        elif val in ["3", "sub", "rtsp-sub", "fast"]:
            current_key = "3"
        elif "rtsp://" in val:
            current_key = "custom"
            discovered_sources["custom"] = {"label": "Custom Stream", "source": args.camera, "mirror": False}

    active_cam = discovered_sources.get(current_key, list(discovered_sources.values())[0])
    current_source = active_cam["source"]
    current_mirror = active_cam.get("mirror", False)
    current_label = active_cam["label"]

    logger.info(f"Starting surveillance stream on: {current_label}")

    # 1. Initialize Hardware Streamer & AI Pipeline
    camera = Camera(source=current_source, mirror=current_mirror)
    camera.start()

    state = AIState()
    engine = SurveillanceEngine(state=state)
    engine.start()

    visualizer = HUDVisualizer(config=ui_config)

    # 2. Setup OpenCV Display Window & Mouse Listener
    cv2.namedWindow(ui_config.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ui_config.window_name, ui_config.window_width, ui_config.window_height)
    cv2.setMouseCallback(ui_config.window_name, on_mouse_click)

    # 3. FPS & Performance Tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    display_fps = 0.0

    logger.info("Surveillance window active.")
    logger.info("GUI Control: Click on '[CAM: ...]' at top to open camera dropdown menu!")
    logger.info("Hotkeys: Press [1] Webcam | [2] RTSP Main | [3] RTSP Sub | [Tab] Dropdown | [Q] Quit")

    try:
        while state.is_running:
            # Handle GUI Dropdown Stream Switch Request
            if ui_state["switch_requested_key"]:
                req_key = ui_state["switch_requested_key"]
                ui_state["switch_requested_key"] = None
                if req_key in discovered_sources:
                    cam_info = discovered_sources[req_key]
                    current_source = cam_info["source"]
                    current_mirror = cam_info.get("mirror", False)
                    current_label = cam_info["label"]
                    logger.info(f"GUI selected stream: {current_label}")
                    camera.set_source(current_source, mirror=current_mirror)

            # Handle Network Rescan Request
            if ui_state["rescan_requested"]:
                ui_state["rescan_requested"] = False
                logger.info("Rescanning local network for cameras...")
                new_cams = discover_all_cameras()
                if new_cams:
                    discovered_sources = new_cams

            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            # Push frame to asynchronous AI engine
            state.update_frame(frame)

            # Measure UI frame rate
            fps_frame_count += 1
            now = time.time()
            if now - fps_start_time >= 1.0:
                display_fps = fps_frame_count / (now - fps_start_time)
                fps_frame_count = 0
                fps_start_time = now

            # Fetch extrapolated track positions, detected faces, and anomalies
            tracks, faces, events, pose_states = state.get_render_state(frame.shape)

            # Render complete visual telemetry HUD with interactive dropdown
            display, clickable_regions = visualizer.render(
                frame=frame,
                tracks=tracks,
                face_detections=faces,
                identities=engine.track_manager.active_tracks,
                pose_states=pose_states,
                events=events,
                fps=display_fps,
                source_label=current_label,
                is_connected=camera.is_connected,
                is_dropdown_open=ui_state["is_dropdown_open"],
                available_cameras=discovered_sources
            )
            ui_state["clickable_regions"] = clickable_regions

            cv2.imshow(ui_config.window_name, display)

            # Keyboard Hotkey Handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # 'q' or ESC
                break
            elif key == 9:  # Tab key toggles dropdown
                ui_state["is_dropdown_open"] = not ui_state["is_dropdown_open"]
            elif key == ord("r") or key == ord("R"):  # Rescan network
                ui_state["rescan_requested"] = True
            elif chr(key) in discovered_sources:  # Number keys '1', '2', '3'..
                sel_key = chr(key)
                cam_info = discovered_sources[sel_key]
                current_source = cam_info["source"]
                current_mirror = cam_info.get("mirror", False)
                current_label = cam_info["label"]
                camera.set_source(current_source, mirror=current_mirror)

    except KeyboardInterrupt:
        logger.info("Shutdown requested by user.")
    finally:
        logger.info("Shutting down surveillance pipeline...")
        state.is_running = False
        engine.stop()
        camera.stop()
        cv2.destroyAllWindows()
        logger.info("System safely halted.")


if __name__ == "__main__":
    main()
