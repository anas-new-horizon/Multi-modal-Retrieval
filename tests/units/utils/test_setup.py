import pytest

from multi_modal_retrieval.utils.setup import Paths


def test_paths_build_dataset_paths(tmp_path):
    paths = Paths()
    paths.base_path = tmp_path

    assert paths.data() == tmp_path / "data" / "TAT-DQA"
    assert paths.file_path("dev", "document-id") == (
        tmp_path / "data" / "TAT-DQA" / "dev" / "document-id.json"
    )
    assert paths.qa_data("dev") == (
        tmp_path / "data" / "TAT-DQA" / "tatdqa_dataset_dev.json"
    )


def test_file_path_rejects_empty_filename(tmp_path):
    paths = Paths()
    paths.base_path = tmp_path

    with pytest.raises(ValueError, match="filename"):
        paths.file_path("dev", "")


def test_chroma_directory_handles_huggingface_model_name(tmp_path):
    paths = Paths()
    paths.base_path = tmp_path

    assert paths.chroma_directory("org/model") == tmp_path / ".chroma" / "org" / "model"


def test_chroma_directory_is_under_base_path(tmp_path):
    paths = Paths()
    paths.base_path = tmp_path

    assert paths.chroma_directory("model") == tmp_path / ".chroma" / "model"
