"""
Document chunking for RAG ingestion.

Splits FedDocument text into overlapping word-window chunks, small
enough to be semantically focused but large enough to keep full
sentences intact in most cases.
"""
from __future__ import annotations

import uuid

from .models import DocumentChunk, FedDocument


class DocumentChunker:

    def __init__(self, chunk_size: int = 200, overlap: int = 40):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, docs: list[FedDocument]) -> list[DocumentChunk]:
        chunks = []

        for doc in docs:
            words = doc.text.split()
            if not words:
                continue

            start = 0
            while start < len(words):
                end = start + self.chunk_size
                chunk_text = " ".join(words[start:end])

                chunks.append(DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    title=doc.title,
                    text=chunk_text,
                    source=doc.source,
                    date=doc.date,
                ))

                if end >= len(words):
                    break
                start += max(1, self.chunk_size - self.overlap)

        return chunks
