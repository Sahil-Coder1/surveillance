from typing import Dict, Optional

from recognition.embedding_generator import EmbeddingGenerator
from recognition.faiss_manager import FaissManager


class Recognizer:

    def __init__(
        self,
        faiss_path: str,
        metadata_path: str,
        threshold: float = 0.45,
    ):

        self.embedding_generator = EmbeddingGenerator()

        self.faiss = FaissManager(
            index_path=faiss_path,
            metadata_path=metadata_path,
        )

        self.threshold = threshold

        self.identity_cache: Dict[int, dict] = {}

    def recognize(self, face_image):

        embedding = self.embedding_generator.generate(face_image)

        if embedding is None:
            return None

        result = self.faiss.search(
            embedding,
            self.threshold,
        )

        return result

    def cache_identity(
        self,
        track_id: int,
        identity: dict,
    ):

        self.identity_cache[track_id] = identity

    def get_cached_identity(
        self,
        track_id: int,
    ) -> Optional[dict]:

        return self.identity_cache.get(track_id)

    def remove_track(
        self,
        track_id: int,
    ):

        if track_id in self.identity_cache:
            del self.identity_cache[track_id]

    def clear_cache(self):

        self.identity_cache.clear()