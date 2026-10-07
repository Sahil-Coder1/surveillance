"""
Smart Campus Surveillance System
Main Entry Point & High-FPS Rendering Pipeline
"""

import time
import cv2
import logging

from config import camera_config, ui_config
from core.camera import Camera
from core.state import AIState
from core.engine import SurveillanceEngine
from core.visualizer import HUDVisualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("Surveillance.Main")


def main():
    logger.info("Initializing Smart Campus Surveillance System...")

    # 1. Initialize Pipeline State & Hardware
    camera = Camera(source=camera_config.source, mirror=camera_config.use_webcam)
    camera.start()

    state = AIState()
    engine = SurveillanceEngine(state=state)
    engine.start()

    visualizer = HUDVisualizer(config=ui_config)

    # 2. Setup OpenCV Window
    cv2.namedWindow(ui_config.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ui_config.window_name, ui_config.window_width, ui_config.window_height)

    # 3. FPS & Performance Tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    display_fps = 0.0

    logger.info("Starting real-time rendering loop. Press 'q' to quit.")

    try:
        while state.is_running:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            # Supply new frame to asynchronous AI engine
            state.update_frame(frame)

            # Measure Render Loop FPS
            fps_frame_count += 1
            now = time.time()
            if now - fps_start_time >= 1.0:
                display_fps = fps_frame_count / (now - fps_start_time)
                fps_frame_count = 0
                fps_start_time = now

            # Fetch extrapolated track positions, detected faces, and current events
            tracks, faces, events, pose_states = state.get_render_state(frame.shape)

            # Render HUD and Bounding Box Badges
            display = visualizer.render(
                frame=frame,
                tracks=tracks,
                face_detections=faces,
                identities=engine.track_manager.active_tracks,
                pose_states=pose_states,
                events=events,
                fps=display_fps,
                is_connected=camera.is_connected
            )

            cv2.imshow(ui_config.window_name, display)

            # Check Keyboard Input
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # 'q' or ESC
                break

    except KeyboardInterrupt:
        logger.info("Shutdown requested by user interrupt.")
    finally:
        logger.info("Shutting down surveillance pipeline...")
        state.is_running = False
        engine.stop()
        camera.stop()
        cv2.destroyAllWindows()
        logger.info("System gracefully halted.")


if __name__ == "__main__":
    main()
