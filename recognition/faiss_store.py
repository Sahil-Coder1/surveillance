"""
FAISS Vector Database and Student Profile Index Store.
"""

import os
import json
import logging
from typing import Optional, Dict, Any, List
import faiss
import numpy as np

logger = logging.getLogger("Surveillance.Recognition.FaissStore")


class FaissStore:
    """
    Manages vector index search and metadata persistence for registered identities.
    """
    def __init__(self, index_path: str, metadata_path: str, embedding_dim: int = 512):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim

        os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
        self.index = self._load_or_create_index()
        self.metadata = self._load_metadata()

    def _load_or_create_index(self) -> faiss.Index:
        if os.path.exists(self.index_path):
            try:
                return faiss.read_index(self.index_path)
            except Exception as e:
                logger.error(f"Failed to read FAISS index from {self.index_path}: {e}")
        return faiss.IndexFlatIP(self.embedding_dim)

    def _load_metadata(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load metadata from {self.metadata_path}: {e}")
        return []

    def save(self):
        """Persists FAISS index binary and metadata JSON to disk."""
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=4)
            logger.info("Successfully persisted FAISS index and metadata.")
        except Exception as e:
            logger.error(f"Error saving FAISS store: {e}")

    def add_embedding(
        self,
        embedding: np.ndarray,
        student_id: str,
        name: str,
        department: str = "N/A",
        year: int = 0
    ):
        """Adds a normalized face vector and associated profile record."""
        emb = embedding.astype(np.float32)
        faiss.normalize_L2(emb)
        self.index.add(emb)
        self.metadata.append({
            "student_id": student_id,
            "name": name,
            "department": department,
            "year": year
        })

    def search(self, embedding: np.ndarray, threshold: float = 0.40) -> Optional[Dict[str, Any]]:
        """
        Executes nearest-neighbor cosine search in index.
        Returns matched identity metadata if similarity >= threshold.
        """
        if self.index.ntotal == 0 or embedding is None:
            return None

        emb = embedding.astype(np.float32)
        faiss.normalize_L2(emb)

        distances, indices = self.index.search(emb, k=1)
        similarity = float(distances[0][0])
        idx = int(indices[0][0])

        if idx == -1 or similarity < threshold:
            return None

        result = dict(self.metadata[idx])
        result["similarity"] = similarity
        return result

    @property
    def total_faces(self) -> int:
        return self.index.ntotal

    def clear(self):
        """Resets the vector index and metadata."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.metadata = []
        self.save()
