"""Create and populate a persistent Chroma vector store."""

from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# Chroma rejects single upserts above ~5461 records.
BATCH_SIZE = 5000


def index_documents(
    documents: Sequence[Document],
    embedding: Embeddings,
    persist_directory: Path,
    collection_name: str = "tatdqa_dev",
) -> Chroma:
    """Add documents to a persistent Chroma collection.

    Document IDs are taken from each document's ``block_uuid`` metadata.

    Args:
        documents: Chunks to embed and store.
        embedding: Embedding implementation used to vectorize the documents.
        persist_directory: Directory where Chroma stores the collection.
        collection_name: Name of the collection to populate.

    Returns:
        The Chroma vector store containing the indexed documents.
    """
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=str(persist_directory),
    )

    documents = list(documents)
    block_ids = [document.metadata.get("block_uuid") for document in documents]
    if any(block_id is None or not str(block_id).strip() for block_id in block_ids):
        raise ValueError("Every document must have a nonempty block_uuid")
    if len(set(block_ids)) != len(block_ids):
        raise ValueError("Document block_uuid values must be unique")

    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        ids = [str(document.metadata["block_uuid"]) for document in batch]
        store.add_documents(documents=batch, ids=ids)

    return store
