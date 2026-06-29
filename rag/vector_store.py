"""
Vector store for RAG — sentence-transformers embeddings + numpy cosine similarity.

In-memory, no external vector DB required. Good fit for a portfolio-scale
corpus (a few dozen Fed documents → a few hundred chunks).

Note on `collection`: MacroAgent calls query(collection="economic_data")
to search a logically separate bucket of macro/economic report chunks.
Since this store is a single flat list, `collection` is treated as a
soft filter on chunk.source when it maps to a known economic source;
otherwise it's accepted but ignored, so callers can pass it safely
either way without raising.
"""
from __future__ import annotations

import logging

import numpy as np

from .models import DocumentChunk, SearchResult

logger = logging.getLogger(__name__)

# Sources considered part of the "economic_data" logical collection.
_ECON_SOURCES = {"cpi_report", "pce_report", "economic_data"}


class VectorStore:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.chunks: list[DocumentChunk] = []
        self.embeddings: np.ndarray | None = None  # shape (n_chunks, dim)
        logger.info("VectorStore ready — embedding model: %s", model_name)

    # ── Ingestion ────────────────────────────────────────────────

    def ingest_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        Add new chunks and (re)compute embeddings only for the new ones,
        appending to the existing embedding matrix. Returns count added.
        """
        if not chunks:
            return 0

        new_texts = [c.text for c in chunks]
        new_embeddings = self.model.encode(
            new_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors → dot product == cosine sim
        ).astype(np.float32)

        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        return len(chunks)

    # ── Retrieval ────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict | None = None,
        collection: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[SearchResult]:
        """
        Semantic search over all ingested chunks.

        Args:
            query_text:  natural language query
            n_results:   max results to return
            where:       optional metadata filter, e.g. {"source": "fomc_minutes"}
            collection:  optional logical bucket name; "economic_data" filters
                         to economic-report sources, anything else is ignored
            date_from:   ISO date string, only return chunks on/after this date
            date_to:     ISO date string, only return chunks on/before this date
        """
        if not self.chunks or self.embeddings is None:
            return []

        query_embedding = self.model.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Embeddings are already unit-normalised, so the dot product IS
        # the cosine similarity — no need to divide by norms again.
        scores = self.embeddings @ query_embedding  # shape (n_chunks,)

        order = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for idx in order:
            chunk = self.chunks[idx]

            if where:
                src_filter = where.get("source")
                if src_filter and chunk.source != src_filter:
                    continue

            if collection == "economic_data" and chunk.source not in _ECON_SOURCES:
                continue

            if date_from and chunk.date and chunk.date < date_from:
                continue
            if date_to and chunk.date and chunk.date > date_to:
                continue

            results.append(SearchResult(
                text=chunk.text,
                title=chunk.title,
                source=chunk.source,
                date=chunk.date,
                score=float(scores[idx]),
            ))

            if len(results) >= n_results:
                break

        return results

    # ── Introspection ────────────────────────────────────────────

    def stats(self) -> dict[str, int]:
        """Chunk counts by source — handy for sanity-checking ingestion."""
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        counts["total"] = len(self.chunks)
        return counts

    def clear(self) -> None:
        self.chunks = []
        self.embeddings = None
