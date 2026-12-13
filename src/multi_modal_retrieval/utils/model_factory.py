"""Build LangChain embedding/chat models from the selection in config/models.yaml."""

import os
from collections.abc import Callable

import torch
import yaml
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
)
from langchain_ollama import ChatOllama
from transformers import BitsAndBytesConfig

from multi_modal_retrieval.utils.setup import Paths


def load_model_config() -> dict:
    with (Paths().base_path / "config" / "models.yaml").open() as file:
        return yaml.safe_load(file)


def _google_key() -> str:
    if not (key := os.getenv("GEMINI_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY in the .env file.")
    return key


def _google_embeddings(model: str) -> Embeddings:
    return GoogleGenerativeAIEmbeddings(model=model, google_api_key=_google_key())


def _huggingface_embeddings(model: str) -> Embeddings:
    return HuggingFaceEmbeddings(model_name=model)


def _google_chat(config: dict) -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=config["model"],
        google_api_key=_google_key(),
        temperature=config.get("temperature", 0),
    )


def _ollama_chat(config: dict) -> BaseChatModel:
    return ChatOllama(model=config["model"], temperature=config.get("temperature", 0))


def _huggingface_chat(config: dict) -> BaseChatModel:
    # 4-bit NF4 requires a CUDA GPU and bitsandbytes.
    if config.get("quantization"):
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    pipeline_kwargs = {"max_new_tokens": 512, "return_full_text": False}
    if config["temperature"] > 0:
        pipeline_kwargs.update(do_sample=True, temperature=config["temperature"])
    llm = HuggingFacePipeline.from_model_id(
        model_id=config["model"],
        task="text-generation",
        device_map="auto",
        model_kwargs={
            "quantization_config": quantization if config.get("quantization") else None
        },
        pipeline_kwargs=pipeline_kwargs,
    )
    return ChatHuggingFace(llm=llm)


EMBEDDING_PROVIDERS: dict[str, Callable[[str], Embeddings]] = {
    "google": _google_embeddings,
    "sentence-transformers": _huggingface_embeddings,
}

CHAT_PROVIDERS: dict[str, Callable[[dict], BaseChatModel]] = {
    "google": _google_chat,
    "huggingface": _huggingface_chat,
    "ollama": _ollama_chat,
}


def _resolve[T](registry: dict[str, T], provider: str, kind: str) -> T:
    try:
        return registry[provider.lower()]
    except KeyError:
        raise ValueError(
            f"Unsupported {kind} provider '{provider}'. Choose from: {sorted(registry)}"
        ) from None


def create_embedder(config: dict) -> Embeddings:
    """Build from the `embedding` config section."""
    builder = _resolve(EMBEDDING_PROVIDERS, config["provider"], "embedding")
    return builder(config["model"])


def create_llm(config: dict) -> BaseChatModel:
    """Build from the `llm` config section."""
    builder = _resolve(CHAT_PROVIDERS, config["provider"], "chat")
    return builder(config)
