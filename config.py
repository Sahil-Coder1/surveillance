"""
System Configuration Module
Provides centralized, strongly-typed settings for AI models, video streams,
vector database, activity detection thresholds, and visualization.
"""

from dataclasses import dataclass
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"


@dataclass(frozen=True)
class CameraConfig:
    use_webcam: bool = False
    webcam_index: int = 0
    # rtsp_url: str = "rtsp://admin:123456@192.168.1.4:5543/a66abb5684c45962d887564f08346e8d/live/channel0"
    rtsp_url: str = "rtsp://admin:123456@192.168.29.53:5543/a66abb5684c45962d887564f08346e8d/live/channel0"
    buffer_size: int = 1
    reconnect_interval_sec: float = 3.0

    @property
    def source(self):
        return self.webcam_index if self.use_webcam else self.rtsp_url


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
