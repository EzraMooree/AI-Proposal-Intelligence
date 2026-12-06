"""RAG layer: index the draft response and the company knowledge base in ChromaDB,
then retrieve page-cited evidence for each client requirement.

Embeddings: ChromaDB's default local MiniLM model (downloaded once, ~80 MB). If it can't be
loaded (offline, blocked download) we fall back to a TF-IDF embedding fitted on the corpus,
so the app always works.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from .documents import Chunk

log = logging.getLogger(__name__)


class TfidfEmbedding(EmbeddingFunction[Documents]):
    """Deterministic, offline embedding. Fitted on the corpus being indexed."""

    def __init__(self, corpus: list[str]):
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=8000
        )
        self.vectorizer.fit(corpus)

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (chromadb signature)
        mat = self.vectorizer.transform(list(input)).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return [row for row in (mat / norms)]

    @staticmethod
    def name() -> str:
        return "tfidf-local"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "TfidfEmbedding":  # pragma: no cover
        raise NotImplementedError


def _default_embedding() -> EmbeddingFunction | None:
    try:
        from chromadb.utils import embedding_functions

        ef = embedding_functions.DefaultEmbeddingFunction()
        ef(["warm-up"])  # forces model download/load now, so failures surface here
        return ef
    except Exception as exc:  # noqa: BLE001
        log.warning("Default embedding unavailable (%s); using TF-IDF fallback.", exc)
        return None


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, 0..1


class EvidenceIndex:
    def __init__(self, chunks: list[Chunk], use_neural: bool = True):
        self.chunks = chunks
        ef = _default_embedding() if use_neural else None
        self.embedding_name = "MiniLM (ChromaDB default)" if ef else "TF-IDF (offline fallback)"
        if ef is None:
            ef = TfidfEmbedding([c.text for c in chunks] or ["empty"])
        self._client = chromadb.EphemeralClient()
        self._col = self._client.create_collection(
            name=f"evidence-{uuid.uuid4().hex[:8]}",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        if chunks:
            self._col.add(
                ids=[f"{i}" for i in range(len(chunks))],
                documents=[c.text for c in chunks],
                metadatas=[{"doc": c.doc_name, "role": c.role, "page": c.page} for c in chunks],
            )

    def search(self, query: str, role: str, k: int) -> list[Hit]:
        n = sum(1 for c in self.chunks if c.role == role)
        if n == 0:
            return []
        res = self._col.query(query_texts=[query], n_results=min(k, n), where={"role": role})
        hits = []
        for idx, dist in zip(res["ids"][0], res["distances"][0]):
            hits.append(Hit(self.chunks[int(idx)], max(0.0, 1.0 - float(dist))))
        return hits
