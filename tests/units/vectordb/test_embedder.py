from pathlib import Path

import pytest
from langchain_core.documents import Document

from multi_modal_retrieval.vectordb import embedder


class FakeChroma:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.batches = []

    def add_documents(self, documents, ids):
        self.batches.append((documents, ids))


def test_index_documents_uses_block_uuids_as_chroma_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(embedder, "Chroma", FakeChroma)
    documents = [
        Document(
            page_content="First block",
            metadata={"block_uuid": "block-1"},
        ),
        Document(
            page_content="Second block",
            metadata={"block_uuid": "block-2"},
        ),
    ]
    embedding = object()

    store = embedder.index_documents(
        documents=documents,
        embedding=embedding,
        persist_directory=tmp_path / "chroma",
    )

    assert isinstance(store, FakeChroma)
    assert store.init_kwargs == {
        "collection_name": "tatdqa_dev",
        "embedding_function": embedding,
        "persist_directory": str(tmp_path / "chroma"),
    }
    assert store.batches == [(documents, ["block-1", "block-2"])]


def test_index_documents_skips_add_when_input_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(embedder, "Chroma", FakeChroma)

    store = embedder.index_documents(
        documents=[],
        embedding=object(),
        persist_directory=Path(tmp_path / "chroma"),
    )

    assert isinstance(store, FakeChroma)
    assert store.batches == []


def test_index_documents_splits_batches_at_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(embedder, "Chroma", FakeChroma)
    documents = [
        Document(page_content=str(index), metadata={"block_uuid": f"block-{index}"})
        for index in range(embedder.BATCH_SIZE + 1)
    ]

    store = embedder.index_documents(documents, object(), tmp_path / "chroma")

    assert [len(batch) for batch, _ in store.batches] == [embedder.BATCH_SIZE, 1]
    assert sum(len(ids) for _, ids in store.batches) == len(documents)


def test_index_documents_rejects_missing_block_uuid(monkeypatch, tmp_path):
    monkeypatch.setattr(embedder, "Chroma", FakeChroma)

    with pytest.raises(ValueError, match="block_uuid"):
        embedder.index_documents(
            [Document(page_content="Missing ID", metadata={})],
            object(),
            tmp_path / "chroma",
        )


def test_index_documents_rejects_duplicate_block_uuid(monkeypatch, tmp_path):
    monkeypatch.setattr(embedder, "Chroma", FakeChroma)
    documents = [
        Document(page_content="First", metadata={"block_uuid": "duplicate"}),
        Document(page_content="Second", metadata={"block_uuid": "duplicate"}),
    ]

    with pytest.raises(ValueError, match="unique"):
        embedder.index_documents(documents, object(), tmp_path / "chroma")
