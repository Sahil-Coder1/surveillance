import json
import os
from typing import Optional

import faiss
import numpy as np


class FaissManager:

    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        embedding_dim: int = 512,
    ):

        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim

        self.index = self._load_or_create_index()
        self.metadata = self._load_metadata()

    # ------------------------------------------------------------------

    def _load_or_create_index(self):

        if os.path.exists(self.index_path):
            return faiss.read_index(self.index_path)

        return faiss.IndexFlatIP(self.embedding_dim)

    # ------------------------------------------------------------------

    def _load_metadata(self):

        if os.path.exists(self.metadata_path):

            with open(self.metadata_path, "r") as file:
                return json.load(file)

        return []

    # ------------------------------------------------------------------

    def save(self):

        faiss.write_index(
            self.index,
            self.index_path,
        )

        with open(self.metadata_path, "w") as file:
            json.dump(
                self.metadata,
                file,
                indent=4,
            )

    # ------------------------------------------------------------------

    def add_embedding(

        self,

        embedding: np.ndarray,

        student_id: str,

        name: str,

        department: str,

        year: int,

    ):

        embedding = embedding.astype(np.float32)

        faiss.normalize_L2(embedding)

        self.index.add(embedding)

        self.metadata.append({

            "student_id": student_id,

            "name": name,

            "department": department,

            "year": year,

        })

    # ------------------------------------------------------------------

    def search(

        self,

        embedding: np.ndarray,

        threshold: float = 0.45,

    ) -> Optional[dict]:

        if self.index.ntotal == 0:
            return None

        embedding = embedding.astype(np.float32)

        faiss.normalize_L2(embedding)

        distances, indices = self.index.search(
            embedding,
            k=1,
        )

        similarity = float(distances[0][0])

        index = int(indices[0][0])

        if index == -1:
            return None

        if similarity < threshold:
            return None

        person = self.metadata[index].copy()

        person["similarity"] = similarity

        return person

    # ------------------------------------------------------------------

    def total_faces(self):

        return self.index.ntotal

    # ------------------------------------------------------------------

    def remove_all(self):

        self.index = faiss.IndexFlatIP(self.embedding_dim)

        self.metadata = []

        self.save()