"""
Face recognition components: ArcFace embeddings and FAISS vector store.
"""

from recognition.embedding import EmbeddingGenerator
from recognition.faiss_store import FaissStore

__all__ = ["EmbeddingGenerator", "FaissStore"]
