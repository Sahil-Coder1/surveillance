"""
ArcFace Face Embedding Generator using InsightFace Buffalo_L.
"""

import warnings
from typing import Optional
import cv2
import numpy as np

# Suppress InsightFace future warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")
from insightface.app import FaceAnalysis


class EmbeddingGenerator:
    """
    Generates normalized 512-dimensional facial feature vectors.
    """
    def __init__(self, ctx_id: int = -1, det_size: tuple = (320, 320)):
        """
        ctx_id: -1 for CPU, 0 for GPU
        """
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"]
        )
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def generate(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extracts L2-normalized 512-d embedding vector for the most prominent face in the crop.
        """
        if face_image is None or face_image.size == 0:
            return None

        if len(face_image.shape) == 2:
            face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)

        faces = self.app.get(face_image)
        if not faces:
            return None

        # Pick the largest detected face in crop
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = face.embedding.astype(np.float32)

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding /= norm

        return embedding.reshape(1, -1)
