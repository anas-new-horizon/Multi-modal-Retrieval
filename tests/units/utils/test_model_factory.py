import pytest

from multi_modal_retrieval.utils import model_factory


def test_load_model_config_reads_embedding_and_llm_sections():
    config = model_factory.load_model_config()

    assert {"provider", "model"} <= config["embedding"].keys()
    assert {"provider", "model"} <= config["llm"].keys()


def test_create_embedder_dispatches_on_provider(monkeypatch):
    monkeypatch.setitem(
        model_factory.EMBEDDING_PROVIDERS, "fake", lambda model: ("embedder", model)
    )

    result = model_factory.create_embedder({"provider": "Fake", "model": "m"})

    assert result == ("embedder", "m")


def test_create_llm_passes_temperature_with_default_zero(monkeypatch):
    monkeypatch.setitem(
        model_factory.CHAT_PROVIDERS,
        "fake",
        lambda config: (config["model"], config.get("temperature", 0)),
    )

    assert model_factory.create_llm({"provider": "fake", "model": "m"}) == ("m", 0)
    assert model_factory.create_llm(
        {"provider": "fake", "model": "m", "temperature": 0.7}
    ) == ("m", 0.7)


@pytest.mark.parametrize(
    "factory", [model_factory.create_embedder, model_factory.create_llm]
)
def test_unknown_provider_raises_value_error(factory):
    with pytest.raises(ValueError, match="Unsupported"):
        factory({"provider": "nope", "model": "m"})


def test_google_key_exits_when_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        model_factory._google_key()


def test_google_key_returns_env_value(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")

    assert model_factory._google_key() == "secret"


def test_huggingface_is_a_registered_chat_provider():
    assert (
        model_factory.CHAT_PROVIDERS["huggingface"] is model_factory._huggingface_chat
    )


@pytest.fixture
def fake_hf(monkeypatch):
    captured = {}

    class FakePipeline:
        @staticmethod
        def from_model_id(**kwargs):
            captured["pipeline"] = kwargs
            return "pipeline"

    monkeypatch.setattr(model_factory, "HuggingFacePipeline", FakePipeline)
    monkeypatch.setattr(model_factory, "ChatHuggingFace", lambda llm: ("chat", llm))
    return captured


def test_huggingface_chat_loads_model_in_4bit(fake_hf):
    result = model_factory._huggingface_chat(
        {"model": "org/model", "temperature": 0, "quantization": True}
    )

    assert result == ("chat", "pipeline")
    kwargs = fake_hf["pipeline"]
    assert kwargs["model_id"] == "org/model"
    assert kwargs["model_kwargs"]["quantization_config"].load_in_4bit is True
    assert "do_sample" not in kwargs["pipeline_kwargs"]


def test_huggingface_chat_samples_when_temperature_positive(fake_hf):
    model_factory._huggingface_chat(
        {"model": "org/model", "temperature": 0.5, "quantization": False}
    )

    pipeline_kwargs = fake_hf["pipeline"]["pipeline_kwargs"]
    assert pipeline_kwargs["do_sample"] is True
    assert pipeline_kwargs["temperature"] == 0.5
