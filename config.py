"""
System Configuration Module
Provides centralized settings for multi-network cameras, AI models,
vector database, activity detection thresholds, and visualization.
"""

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any

# Disable OpenCV OpenCL globally to prevent Intel GPU driver compiler crashes (kernel.errors.txt)
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"
os.environ["OPENCV_OPENCL_RUNTIME"] = ""
try:
    import cv2
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

# Force RTSP TCP transport
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Base directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"


@dataclass(frozen=True)
class NetworkCameraPreset:
    """Pre-configured IP Camera settings for different network environments."""
    name: str
    ip: str
    port: int
    main_url: str
    sub_url: str


# Pre-configured Network Camera Profiles
CAMERA_PRESETS: Dict[str, NetworkCameraPreset] = {
    "network_29": NetworkCameraPreset(
        name="Campus/Office (192.168.29.53)",
        ip="192.168.29.53",
        port=5543,
        main_url="rtsp://admin:123456@192.168.29.53:5543/a66abb5684c45962d887564f08346e8d/live/channel0",
        sub_url="rtsp://admin:123456@192.168.29.53:5543/a66abb5684c45962d887564f08346e8d/live/channel1"
    ),
    "network_0": NetworkCameraPreset(
        name="Home/Lab (192.168.0.105)",
        ip="192.168.0.105",
        port=5543,
        main_url="rtsp://admin:123456@192.168.0.105:5543/a66abb5684c45962d887564f08346e8d/live/channel0",
        sub_url="rtsp://admin:123456@192.168.0.105:5543/a66abb5684c45962d887564f08346e8d/live/channel1"
    )
}


@dataclass(frozen=True)
class CameraConfig:
    use_webcam: bool = False
    webcam_index: int = 0
    buffer_size: int = 1
    reconnect_interval_sec: float = 3.0

    @staticmethod
    def is_host_reachable(ip: str, port: int = 5543, timeout: float = 0.5) -> bool:
        """Quickly checks if a camera host is online on the current network."""
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            res = s.connect_ex((ip, port))
            return res == 0
        except Exception:
            return False
        finally:
            s.close()

    def get_available_sources(self) -> Dict[str, Dict[str, Any]]:
        """Returns all configured cameras and webcams with reachability status."""
        sources = {
            "1": {"label": "Webcam (Built-in / USB)", "source": self.webcam_index, "mirror": True, "type": "webcam"}
        }

        counter = 2
        for key, preset in CAMERA_PRESETS.items():
            is_online = self.is_host_reachable(preset.ip, preset.port)
            status_tag = "ONLINE" if is_online else "OFFLINE"

            # Main Stream
            sources[str(counter)] = {
                "label": f"{preset.name} - HD Main Stream [{status_tag}]",
                "source": preset.main_url,
                "mirror": False,
                "type": "rtsp",
                "is_online": is_online
            }
            counter += 1

            # Sub Stream
            sources[str(counter)] = {
                "label": f"{preset.name} - Fast Sub Stream [{status_tag}]",
                "source": preset.sub_url,
                "mirror": False,
                "type": "rtsp",
                "is_online": is_online
            }
            counter += 1

        return sources

    @property
    def source(self) -> Any:
        """Auto-resolves the active camera based on current network reachability."""
        if self.use_webcam:
            return self.webcam_index

        # Auto-detect reachable network preset
        for preset in CAMERA_PRESETS.values():
            if self.is_host_reachable(preset.ip, preset.port):
                return preset.main_url

        # Fallback to the first configured preset
        first_preset = list(CAMERA_PRESETS.values())[0]
        return first_preset.main_url


@dataclass(frozen=True)
class ModelConfig:
    # Person Detection & Pose
    yolo_pose_path: str = str(MODELS_DIR / "yolo11n-pose_openvino_model")
    pose_img_size: int = 320
    pose_confidence: float = 0.25

    # Face Detection & Recognition
    yunet_model_path: str = str(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    face_img_size: int = 320
    face_confidence: float = 0.35
    face_recognition_threshold: float = 0.40  # Cosine similarity threshold

    # Weapon Detection
    weapon_model_path: str = str(MODELS_DIR / "yolo11n_openvino_model")
    weapon_img_size: int = 320
    weapon_confidence: float = 0.40
    weapon_check_interval: int = 3  # Run every N-th AI frame


@dataclass(frozen=True)
class StorageConfig:
    known_faces_dir: str = str(BASE_DIR / "known_faces")
    faiss_index_path: str = str(EMBEDDINGS_DIR / "index.faiss")
    faiss_metadata_path: str = str(EMBEDDINGS_DIR / "metadata.json")
    embedding_dim: int = 512
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "campus_surveillance"


@dataclass(frozen=True)
class ActivityConfig:
    run_velocity_threshold: float = 0.85
    walk_velocity_threshold: float = 0.15
    velocity_window_len: int = 15

    loiter_time_limit_sec: float = 10.0
    loiter_radius_px: float = 75.0

    fight_proximity_ratio: float = 1.2
    fight_activity_threshold: float = 0.5
    fight_min_duration_sec: float = 0.8

    fall_aspect_ratio_threshold: float = 0.85
    fall_vertical_span_threshold: float = 0.4
    fall_min_duration_sec: float = 0.5


@dataclass(frozen=True)
class UIConfig:
    window_name: str = "Smart Campus Surveillance AI"
    window_width: int = 1280
    window_height: int = 720


# Default Global Configuration Instances
camera_config = CameraConfig()
model_config = ModelConfig()
storage_config = StorageConfig()
activity_config = ActivityConfig()
ui_config = UIConfig()
