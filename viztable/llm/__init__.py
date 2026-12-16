from __future__ import annotations
from typing import Any

_VALID_PROVIDERS = {"locallm", "litellm", "llamacpp"}

def get_llm(
    provider: str = "locallm",
    backend: str | None = None,
    **kw: Any,
):
    if provider not in _VALID_PROVIDERS:
        raise ValueError(
            f"Unknown provider: {provider!r}. "
            f"Must be one of: {', '.join(sorted(_VALID_PROVIDERS))}"
        )
    if provider == "locallm":
        from viztable.llm.locallm_provider import get_llm as _get
        return _get(**kw)
    elif provider == "litellm":
        from viztable.llm.litellm_provider import get_llm as _get
        return _get(backend=backend, **kw)
    elif provider == "llamacpp":
        from viztable.llm.llamacpp_provider import get_llm as _get
        return _get(**kw)
    else:
        raise ValueError(f"Unhandled provider: {provider!r}")
