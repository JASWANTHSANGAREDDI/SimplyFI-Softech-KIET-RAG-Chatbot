"""FAISS vector database wrapper for storing and searching document embeddings."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from src.preprocessing import Document


@dataclass(frozen=True)
class SearchHit:
    """Single similarity search result pairing a Document with its score and rank."""

    document: Document
    score: float
    rank: int


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Ensure vectors are contiguous float32 and L2-normalized for cosine similarity."""
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class FAISSVectorStore:
    """In-memory and persistable FAISS IndexFlatIP store for cosine similarity search."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dimension = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.documents: list[Document] = []

    @property
    def size(self) -> int:
        """Return total number of indexed documents."""
        return len(self.documents)

    def add_documents(self, documents: Sequence[Document], embeddings: np.ndarray) -> None:
        """Insert documents and their corresponding embeddings into the FAISS index."""
        doc_list = list(documents)
        if not doc_list:
            raise ValueError("Cannot add an empty list of documents to the vector store.")

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
        if arr.shape[0] != len(doc_list):
            raise ValueError(
                f"Document count ({len(doc_list)}) does not match embedding count ({arr.shape[0]})."
            )
        if arr.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({arr.shape[1]}) does not match index dimension ({self.dimension})."
            )

        normalized = _normalize_vectors(arr)
        self.index.add(normalized)
        self.documents.extend(doc_list)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchHit]:
        """Search the FAISS index for the top-k most similar documents."""
        if self.size == 0:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.shape != (1, self.dimension):
            raise ValueError(
                f"Query embedding shape {query_vec.shape} does not match (1, {self.dimension})."
            )

        normalized_query = _normalize_vectors(query_vec)
        k = min(top_k, self.size)
        scores, indices = self.index.search(normalized_query, k)

        hits: list[SearchHit] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= self.size:
                continue
            hits.append(
                SearchHit(
                    document=self.documents[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
        return hits

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and document metadata to disk."""
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(target_dir / "index.faiss"))
        payload = {
            "dimension": self.dimension,
            "documents": [asdict(doc) for doc in self.documents],
        }
        (target_dir / "documents.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a persisted FAISS index and document metadata from disk."""
        target_dir = Path(directory)
        index_path = target_dir / "index.faiss"
        docs_path = target_dir / "documents.json"
        if not index_path.exists() or not docs_path.exists():
            raise FileNotFoundError(f"Persisted vector store not found in {target_dir}")

        payload = json.loads(docs_path.read_text(encoding="utf-8"))
        store = cls(dimension=int(payload["dimension"]))
        store.index = faiss.read_index(str(index_path))
        store.documents = [Document(**doc_dict) for doc_dict in payload["documents"]]

        if store.index.ntotal != len(store.documents):
            raise ValueError(
                f"Corrupted vector store: index has {store.index.ntotal} vectors "
                f"but metadata has {len(store.documents)} documents."
            )
        return store
