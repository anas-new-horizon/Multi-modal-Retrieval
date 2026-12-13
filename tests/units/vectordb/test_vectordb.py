from multi_modal_retrieval.vectordb import vectordb


def test_run_db_indexes_blocks_with_given_embedder(monkeypatch, tmp_path, capsys):
    blocks = [object(), object()]
    embedder = object()
    store = object()
    calls = {}

    monkeypatch.setattr(
        vectordb,
        "Paths",
        lambda: type(
            "TestPaths", (), {"chroma_directory": lambda self, name: tmp_path / name}
        )(),
    )
    monkeypatch.setattr(vectordb, "load_documents_from_directory", lambda paths: blocks)

    def index_documents(**kwargs):
        calls.update(kwargs)
        return store

    monkeypatch.setattr(vectordb, "index_documents", index_documents)

    result = vectordb.run_db(embedder, {"embedding": {"model": "test-model"}})

    assert result is store
    assert calls == {
        "documents": blocks,
        "embedding": embedder,
        "persist_directory": tmp_path / "test-model",
    }
    assert "Loaded 2 blocks" in capsys.readouterr().out
