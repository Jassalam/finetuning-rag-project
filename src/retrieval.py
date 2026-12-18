"""Chunk policies, embed them, index them in Qdrant, and retrieve with a threshold."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .data import PolicyDocument

COLLECTION = "northstar_policies"


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    position: int  # 0-based paragraph index inside the document
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.position}"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[RetrievedChunk]  # top-k, best first, before thresholding
    min_score: float  # answer gate: the top hit must reach this
    context_min_score: float | None = None  # other hits must reach this to enter the context; None = min_score

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else -1.0

    @property
    def supported(self) -> bool:
        """Evidence is usable only if the best hit clears the threshold."""
        return self.top_score >= self.min_score

    @property
    def evidence(self) -> list[RetrievedChunk]:
        """Chunks passed to the generator: the top hit if it clears the gate, plus
        every other top-k hit that clears the context threshold (by default the
        same value, so every top-k hit above MIN_SCORE)."""
        if not self.supported:
            return []
        floor = self.min_score if self.context_min_score is None else self.context_min_score
        return self.hits[:1] + [h for h in self.hits[1:] if h.score >= floor]

    @property
    def source_ids(self) -> list[str]:
        """Distinct document IDs in the usable evidence, rank order."""
        return list(dict.fromkeys(h.chunk.doc_id for h in self.evidence))


def chunk_documents(docs: list[PolicyDocument]) -> list[Chunk]:
    """One chunk per paragraph.

    The policies are short and every paragraph states one self-contained
    rule, so paragraphs are the natural citation unit. Line wraps inside a
    paragraph are joined so the embedder sees clean sentences.
    """
    chunks = []
    for doc in docs:
        paragraphs = [" ".join(p.split()) for p in doc.text.split("\n\n") if p.strip()]
        chunks.extend(Chunk(doc.doc_id, doc.title, i, p) for i, p in enumerate(paragraphs))
    return chunks


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, revision: str | None):
        from sentence_transformers import SentenceTransformer

        self.name = f"{model_name}@{revision}" if revision else model_name
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests only. Not semantic."""

    name = "hash-embedder (test only)"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                token = token.strip(".,?!:;[]()")
                if token:
                    out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class PolicyIndex:
    """Qdrant collection that keeps doc ID, title, position, and text per chunk."""

    def __init__(self, embedder: Embedder, storage_path: Path | None = None):
        self.embedder = embedder
        self.client = QdrantClient(path=str(storage_path)) if storage_path else QdrantClient(":memory:")

    def build(self, chunks: list[Chunk]) -> None:
        vectors = self.embedder.encode([c.text for c in chunks])
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE)
        )
        self.client.upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=i,
                    vector=vec.tolist(),
                    payload={"doc_id": c.doc_id, "title": c.title, "position": c.position, "text": c.text},
                )
                for i, (c, vec) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def search(
        self, query: str, top_k: int, min_score: float, context_min_score: float | None = None
    ) -> RetrievalResult:
        vector = self.embedder.encode([query])[0].tolist()
        points = self.client.query_points(COLLECTION, query=vector, limit=top_k, with_payload=True).points
        hits = [
            RetrievedChunk(
                Chunk(p.payload["doc_id"], p.payload["title"], p.payload["position"], p.payload["text"]),
                float(p.score),
            )
            for p in points
        ]
        return RetrievalResult(query=query, hits=hits, min_score=min_score, context_min_score=context_min_score)
