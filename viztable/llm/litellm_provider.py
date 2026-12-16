from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

_HERE = Path(__file__).parent
_PROJECT_ROOT = _HERE.parent.parent
_DEFAULT_ENV = _PROJECT_ROOT / ".litellm.env"

_VALID_BACKENDS = {"ollama", "llamacpp_server", "remote"}

def _load_env(env_path: str | Path | None) -> dict:
    path = Path(env_path) if env_path else _DEFAULT_ENV
    if not path.exists():
        raise FileNotFoundError(
            f".litellm.env not found at {path}. "
        )
    try:
        from dotenv import dotenv_values
    except ImportError:
        raise ImportError("python-dotenv is required: pip install python-dotenv")
    return dict(dotenv_values(path))

def _strip_provider_prefix(model: str) -> str:
    if "/" in model:
        return model.split("/", 1)[1]
    return model

def get_llm(
    env_path: str | Path | None = None,
    backend: str | None = None,
    **overrides: Any,
) -> BaseChatModel:
    config = _load_env(env_path)

    active = (backend or config.get("LITELLM_BACKEND") or "ollama").strip().lower()
    if active not in _VALID_BACKENDS:
        raise ValueError(
            f"LITELLM_BACKEND={active!r} is invalid. "
            f"Must be one of: {', '.join(sorted(_VALID_BACKENDS))}"
        )

    prefix = {
        "ollama":          "LITELLM_OLLAMA_",
        "llamacpp_server": "LITELLM_LLAMACPP_",
        "remote":          "LITELLM_REMOTE_",
    }[active]

    model       = overrides.get("model")    or config.get(f"{prefix}MODEL")       or "gemma4:12b"
    api_base    = overrides.get("api_base") or config.get(f"{prefix}API_BASE")    or None
    api_key     = overrides.get("api_key")  or config.get(f"{prefix}API_KEY")     or "litellm"
    temperature = float(overrides.get("temperature") or config.get(f"{prefix}TEMPERATURE") or 0.3)
    max_tokens  = int(overrides.get("max_tokens")    or config.get(f"{prefix}MAX_TOKENS")   or 131072)

    model = _strip_provider_prefix(model)

    logger.info("[litellm_provider] backend=%s model=%s api_base=%s", active, model, api_base)

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "langchain-openai is required: pip install langchain-openai"
        )

    return ChatOpenAI(
        model=model,
        base_url=api_base,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
