"""
Face Detection and Recognition Pipeline (OpenCV YuNet + ArcFace + FAISS).
"""

import os
import glob
import logging
from typing import Optional, Tuple
import cv2
import numpy as np

from recognition.embedding import EmbeddingGenerator
from recognition.faiss_store import FaissStore
from config import model_config, storage_config

logger = logging.getLogger("Surveillance.Detectors.FaceDetector")


class FaceDetector:
    """High-speed face detector using OpenCV YuNet ONNX model coupled with ArcFace vector search."""

    def __init__(
        self,
        model_path: str = model_config.yunet_model_path,
        imgsz: int = model_config.face_img_size,
        conf: float = model_config.face_confidence,
        faiss_store: Optional[FaissStore] = None
    ):
        self.imgsz = imgsz
        self.conf = conf

        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(imgsz, imgsz),
            score_threshold=conf,
            nms_threshold=0.3,
            top_k=5000
        )

        self.embedding_generator = EmbeddingGenerator()
        self.faiss_store = faiss_store or FaissStore(
            index_path=storage_config.faiss_index_path,
            metadata_path=storage_config.faiss_metadata_path,
            embedding_dim=storage_config.embedding_dim,
            mongo_uri=storage_config.mongo_uri,
            mongo_db_name=storage_config.mongo_db_name
        )

        self._bootstrap_known_faces()

    def _bootstrap_known_faces(self):
        """Bootstraps FAISS database from known_faces directory and MongoDB if index is empty."""
        if self.faiss_store.total_faces > 0:
            logger.info(f"Loaded existing FAISS index with {self.faiss_store.total_faces} registered identities.")
            return

        known_dir = storage_config.known_faces_dir
        os.makedirs(known_dir, exist_ok=True)
        image_paths = glob.glob(os.path.join(known_dir, "*"))

        if not image_paths:
            logger.info("No reference photos found in 'known_faces' directory.")
            return

        logger.info("Bootstrapping FAISS database from 'known_faces' and MongoDB records...")
        mongo_lookup = {}
        try:
            import pymongo
            client = pymongo.MongoClient(storage_config.mongo_uri, serverSelectionTimeoutMS=1500)
            client.server_info()
            db = client[storage_config.mongo_db_name]
            for s in db["students"].find({}):
                if s.get("name"):
                    mongo_lookup[s["name"].lower()] = s
        except Exception:
            pass

        count = 0
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue

            raw_name = os.path.splitext(filename)[0]
            base_name = raw_name.split("_")[0].split("-")[0]
            name = "".join([c for c in base_name if not c.isdigit()]).strip().capitalize()

            img = cv2.imread(img_path)
            if img is None:
                continue

            embedding = self.embedding_generator.generate(img)
            if embedding is not None:
                doc = mongo_lookup.get(name.lower())
                student_id = doc.get("student_id") if doc else f"STU_{abs(hash(name)) % 100000:05d}"
                department = doc.get("department", "Campus") if doc else "Campus"
                year = doc.get("year", 1) if doc else 1

                self.faiss_store.add_embedding(
                    embedding,
                    student_id=student_id,
                    name=name,
                    department=department,
                    year=year
                )
                count += 1
                logger.info(f"Registered identity: {name} ({filename})")

        if count > 0:
            self.faiss_store.save()
            logger.info(f"Bootstrapped {count} identities into FAISS vector database.")

    def detect(self, frame: np.ndarray, **kwargs) -> Optional[np.ndarray]:
        """Runs YuNet face localization directly on frame dimensions."""
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces

    def recognize_face(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        threshold: float = model_config.face_recognition_threshold
    ) -> Tuple[str, int]:
        """Extracts face crop with padding, computes ArcFace embedding, and matches against FAISS."""
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        box_w, box_h = x2 - x1, y2 - y1

        pad_x = int(box_w * 0.35)
        pad_y = int(box_h * 0.35)

        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_y)

        face_crop = frame[py1:py2, px1:px2]
        if face_crop.size > 0:
            embedding = self.embedding_generator.generate(face_crop)
            if embedding is not None:
                match = self.faiss_store.search(embedding, threshold=threshold)
                if match is not None:
                    sim = match["similarity"]
                    norm_score = (sim - threshold) / max(0.01, (0.75 - threshold))
                    calibrated_pct = int(min(99, max(70, round(70.0 + norm_score * 28.0))))
                    return match["name"], calibrated_pct

        return "Unknown", 0
