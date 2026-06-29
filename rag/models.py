"""
Shared dataclasses for the RAG pipeline.
"""
from dataclasses import dataclass


@dataclass
class FedDocument:
    title: str
    text: str
    source: str
    date: str
    url: str = ""


@dataclass
class DocumentChunk:
    chunk_id: str
    title: str
    text: str
    source: str
    date: str


@dataclass
class SearchResult:
    text: str
    title: str
    source: str
    date: str
    score: float
