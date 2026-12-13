"""Sentence Transformer embedding generation utilities."""

from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper around SentenceTransformer ensuring normalized, consistent embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        dim = get_dim() if callable(get_dim) else None
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for model '{model_name}'.")
        self.dimension: int = int(dim)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode a sequence of document texts into L2-normalized float32 embeddings."""
        text_list = [str(t).strip() for t in texts]
        if not text_list:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self._model.encode(
            text_list,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user query into an L2-normalized 1D float32 embedding."""
        cleaned = " ".join(str(query).split())
        if not cleaned:
            raise ValueError("Query must not be empty.")

        embedding = self._model.encode(
            [cleaned],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding[0], dtype=np.float32)
