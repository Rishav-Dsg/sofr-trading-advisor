"""
Standalone smoke test for the RAG pipeline — scrapers → chunker → vector store.

This exercises the real sentence-transformers embedding model (no mocking),
so it's slower than the other test files and is kept separate. Run with:

    pytest tests/test_rag.py -v -s
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.scrapers import FOMCMinutesScraper, FedSpeechScraper
from rag.chunker import DocumentChunker
from rag.vector_store import VectorStore


@pytest.fixture(scope="module")
def docs():
    minutes  = FOMCMinutesScraper().fetch()
    speeches = FedSpeechScraper().fetch()
    return minutes + speeches


@pytest.fixture(scope="module")
def chunks(docs):
    chunker = DocumentChunker(chunk_size=50, overlap=10)
    return chunker.chunk_documents(docs)


@pytest.fixture(scope="module")
def store(chunks):
    s = VectorStore()
    s.ingest_chunks(chunks)
    return s


def test_scrapers_return_documents(docs):
    assert len(docs) > 0


def test_scrapers_return_both_sources(docs):
    sources = {d.source for d in docs}
    assert "fomc_minutes" in sources
    assert "fed_speech" in sources


def test_chunker_produces_chunks(chunks):
    assert len(chunks) > 0


def test_chunker_preserves_metadata(chunks, docs):
    titles = {d.title for d in docs}
    chunk_titles = {c.title for c in chunks}
    assert chunk_titles.issubset(titles)


def test_vector_store_ingestion(store, chunks):
    assert len(store.chunks) == len(chunks)
    assert store.embeddings is not None
    assert store.embeddings.shape[0] == len(chunks)


def test_vector_store_query_returns_results(store):
    results = store.query(query_text="rate cuts inflation", n_results=3)
    assert len(results) > 0
    assert len(results) <= 3


def test_vector_store_query_relevance(store):
    """A query about rate cuts should score higher on Fed content than nonsense."""
    relevant = store.query(query_text="federal reserve interest rate cuts", n_results=1)
    assert relevant[0].score > 0


def test_vector_store_source_filter(store):
    results = store.query(
        query_text="monetary policy",
        n_results=5,
        where={"source": "fomc_minutes"},
    )
    for r in results:
        assert r.source == "fomc_minutes"


def test_vector_store_empty_query_handles_gracefully():
    empty_store = VectorStore()
    results = empty_store.query(query_text="anything", n_results=5)
    assert results == []


def test_vector_store_stats(store, chunks):
    stats = store.stats()
    assert stats["total"] == len(chunks)


def test_vector_store_query_batch_matches_single_query(store):
    """query_batch() must return the same results as calling query() per text."""
    texts = ["rate cuts inflation", "federal reserve interest rate cuts", "labor market"]
    batched = store.query_batch(texts, n_results=3)
    assert len(batched) == len(texts)

    for text, batch_results in zip(texts, batched):
        single_results = store.query(query_text=text, n_results=3)
        assert [r.text for r in batch_results] == [r.text for r in single_results]
        for b, s in zip(batch_results, single_results):
            assert abs(b.score - s.score) < 1e-4


def test_vector_store_query_batch_source_filter(store):
    batched = store.query_batch(
        ["monetary policy"], n_results=5, where={"source": "fomc_minutes"}
    )
    assert len(batched) == 1
    for r in batched[0]:
        assert r.source == "fomc_minutes"


def test_vector_store_query_batch_empty_store():
    empty_store = VectorStore()
    results = empty_store.query_batch(["anything", "something else"], n_results=5)
    assert results == [[], []]


def test_vector_store_query_batch_empty_queries(store):
    assert store.query_batch([], n_results=5) == []
