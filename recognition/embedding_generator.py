from typing import Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class EmbeddingGenerator:

    def __init__(
        self,
        det_size=(640, 640),
        ctx_id=0,
    ):
        """
        ctx_id = 0  -> GPU
        ctx_id = -1 -> CPU
        """

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.app.prepare(
            ctx_id=ctx_id,
            det_size=det_size,
        )

    def generate(
        self,
        face_image: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Generate a normalized 512-dimensional embedding
        from a cropped face image.
        """

        if face_image is None:
            return None

        if len(face_image.shape) == 2:
            face_image = cv2.cvtColor(
                face_image,
                cv2.COLOR_GRAY2BGR,
            )

        faces = self.app.get(face_image)

        if len(faces) == 0:
            return None

        face = max(
            faces,
            key=lambda x: (
                x.bbox[2] - x.bbox[0]
            ) * (
                x.bbox[3] - x.bbox[1]
            ),
        )

        embedding = face.embedding.astype(np.float32)

        embedding /= np.linalg.norm(embedding)

        return embedding.reshape(1, -1)