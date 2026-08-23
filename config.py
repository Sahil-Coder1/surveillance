# Camera Source
USE_WEBCAM = False

WEBCAM_INDEX = 0

# RTSP_URL = "rtsp://admin:123456@192.168.1.4:5543/a66abb5684c45962d887564f08346e8d/live/channel0"
RTSP_URL = "rtsp://admin:123456@192.168.29.53:5543/a66abb5684c45962d887564f08346e8d/live/channel0"

WINDOW_NAME = "Smart Campus Surveillance"

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

MODEL_PATH = "models/yolov8s.pt"

IMG_SIZE = 320

CONFIDENCE = 0.30

PERSON_CLASS = 0

YUNET_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"

FACE_CONFIDENCE = 0.4

# FAISS Database Configuration
FAISS_INDEX_PATH = "data/embeddings/index.faiss"
FAISS_METADATA_PATH = "data/embeddings/metadata.json"
RECOGNITION_THRESHOLD = 0.45  # Cosine Similarity threshold

CAMERA_SOURCE = WEBCAM_INDEX if USE_WEBCAM else RTSP_URL