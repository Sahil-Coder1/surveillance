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
    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        embedding_dim: int = 512,
        mongo_uri: Optional[str] = None,
        mongo_db_name: Optional[str] = None
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim

        os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
        self.index = self._load_or_create_index()
        self.metadata = self._load_metadata()

        if mongo_uri and mongo_db_name:
            self.sync_from_mongodb(mongo_uri, mongo_db_name)

    def sync_from_mongodb(self, mongo_uri: str, db_name: str):
        """Regenerates and synchronizes metadata.json on startup directly from MongoDB."""
        try:
            import pymongo
            client = pymongo.MongoClient(mongo_uri, serverSelectionTimeoutMS=1500)
            client.server_info()
            db = client[db_name]
            mongo_students = list(db["students"].find({}))
            if not mongo_students:
                return

            # Case 1: If metadata is empty but index already has vectors matching student count
            if not self.metadata and self.index.ntotal == len(mongo_students):
                self.metadata = [
                    {
                        "student_id": s.get("student_id"),
                        "name": s.get("name"),
                        "department": s.get("department", "Campus"),
                        "year": s.get("year", 1)
                    }
                    for s in mongo_students
                ]
                self.save()
                logger.info(f"Regenerated metadata.json from MongoDB with {len(self.metadata)} student records.")
                return

            # Case 2: Update existing metadata records with latest profile data from MongoDB
            mongo_by_id = {s.get("student_id"): s for s in mongo_students if s.get("student_id")}
            mongo_by_name = {s.get("name", "").lower(): s for s in mongo_students if s.get("name")}

            updated = False
            for entry in self.metadata:
                sid = entry.get("student_id")
                name = entry.get("name", "").lower()
                doc = mongo_by_id.get(sid) or mongo_by_name.get(name)
                if doc:
                    entry["student_id"] = doc.get("student_id", entry.get("student_id"))
                    entry["name"] = doc.get("name", entry.get("name"))
                    entry["department"] = doc.get("department", entry.get("department", "Campus"))
                    entry["year"] = doc.get("year", entry.get("year", 1))
                    updated = True

            if updated:
                self.save()
                logger.info("Refreshed metadata.json on startup from MongoDB.")
        except Exception as e:
            logger.debug(f"MongoDB metadata sync skipped: {e}")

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
