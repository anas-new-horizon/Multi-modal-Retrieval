"""Build the development split's persistent text vector index."""

from langchain_chroma import Chroma

from multi_modal_retrieval.utils.model_factory import create_embedder, load_model_config
from multi_modal_retrieval.utils.setup import Paths
from multi_modal_retrieval.vectordb.embedder import index_documents
from multi_modal_retrieval.vectordb.loader import load_documents_from_directory


def run_db(embedder, model_config) -> Chroma:
    """Load, embed, and index the development dataset.

    Raises:
        SystemExit: If the loader returns no text blocks.
    """
    paths = Paths()

    blocks = load_documents_from_directory(paths)

    persist_directory = paths.chroma_directory(model_config["embedding"]["model"])
    store = index_documents(
        documents=blocks,
        embedding=embedder,
        persist_directory=persist_directory,
    )

    print(f"Loaded {len(blocks)} blocks and indexed {len(blocks)} chunks.")
    print(f"Chroma collection stored at: {persist_directory}")
    return store


if __name__ == "__main__":
    model_config = load_model_config()
    embedder = create_embedder(model_config["embedding"])
    run_db(embedder, model_config)
