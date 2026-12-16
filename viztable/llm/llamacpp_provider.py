from __future__ import annotations

import logging
import os
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen, Request

import json

from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "http://localhost:11434"
_DEFAULT_TEMPERATURE = 0.3
_DEFAULT_MAX_TOKENS = 131072
_API_KEY = "llamacpp"

def _check_server(api_base: str, timeout: float = 5.0) -> None:
    health_url = f"{api_base}/health"
    try:
        req = Request(health_url, method="GET")
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise ConnectionError(
                    f"llama-server at {api_base} returned HTTP {resp.status} on /health"
                )
    except (URLError, OSError) as exc:
        raise ConnectionError(
            f"Cannot reach llama-server at {api_base}. "
            f"Is llama-server running? Error: {exc}"
        ) from exc

def _discover_model(api_base: str, timeout: float = 5.0) -> str:
    models_url = f"{api_base}/v1/models"
    try:
        req = Request(models_url, method="GET")
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (URLError, OSError, json.JSONDecodeError) as exc:
        raise ConnectionError(
            f"Failed to query models from {models_url}: {exc}"
        ) from exc

    models = data.get("data", [])
    if not models:
        raise RuntimeError(
            f"No models available at {models_url}. "
            "Is a model loaded in llama-server?"
        )

    model_id = models[0].get("id", "unknown")
    logger.info("[llamacpp_provider] Discovered model: %s", model_id)
    return model_id

def get_llm(
    api_base: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    check_health: bool = True,
    **kwargs: Any,
) -> BaseChatModel:
    api_base = api_base or os.environ.get("LLAMACPP_API_BASE", _DEFAULT_API_BASE)
    temperature = (
        temperature if temperature is not None
        else float(os.environ.get("LLAMACPP_TEMPERATURE", _DEFAULT_TEMPERATURE))
    )
    max_tokens = (
        max_tokens if max_tokens is not None
        else int(os.environ.get("LLAMACPP_MAX_TOKENS", _DEFAULT_MAX_TOKENS))
    )

    if check_health:
        _check_server(api_base)

    model = model or os.environ.get("LLAMACPP_MODEL") or _discover_model(api_base)

    logger.info(
        "[llamacpp_provider] Connecting: api_base=%s model=%s temperature=%s max_tokens=%s",
        api_base, model, temperature, max_tokens,
    )

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "langchain-openai is required: pip install langchain-openai"
        )

    return ChatOpenAI(
        model=model,
        base_url=f"{api_base}/v1",
        api_key=_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
