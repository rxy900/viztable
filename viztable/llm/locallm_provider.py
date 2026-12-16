from __future__ import annotations

import json
import logging
import os
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen, Request

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "http://localhost:11434"
_DEFAULT_HOST = "localhost"
_DEFAULT_PORT = 11434
_DEFAULT_TEMPERATURE = 0.3
_DEFAULT_MAX_TOKENS = 131072
_DEFAULT_SYSTEM_PROMPT = (
    "You are a data analysis assistant. Focus exclusively on analysing, "
    "summarising, and interpreting tabular datasets. Provide clear, concise, "
    "and factual answers grounded in the data provided. Use statistical "
    "reasoning where appropriate. Format responses in Markdown with tables "
    "or bullet points when they aid clarity."
)

class _AIMessage:

    __slots__ = ("content",)

    def __init__(self, content: str):
        self.content = content

    def __str__(self) -> str:
        return self.content

    def __repr__(self) -> str:
        return f"_AIMessage(content={self.content!r:.80})"

class LocalLLM:

    def __init__(
        self,
        api_base: str = _DEFAULT_API_BASE,
        model: str = "auto",
        temperature: float = _DEFAULT_TEMPERATURE,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        system_prompt: str | None = _DEFAULT_SYSTEM_PROMPT,
        timeout: float = 600.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.timeout = timeout

    def invoke(self, prompt: str | list, max_tokens: int | None = None, **kwargs: Any) -> _AIMessage:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif isinstance(prompt, list):
            for msg in prompt:
                if isinstance(msg, dict):
                    messages.append(msg)
                elif hasattr(msg, "content") and hasattr(msg, "type"):
                    messages.append({
                        "role": getattr(msg, "type", "user"),
                        "content": msg.content,
                    })
                else:
                    messages.append({"role": "user", "content": str(msg)})
        else:
            messages.append({"role": "user", "content": str(prompt)})

        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "stream": False,
        }).encode("utf-8")

        url = f"{self.api_base}/v1/chat/completions"
        req = Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except URLError as exc:
            raise ConnectionError(
                f"Failed to reach llama-server at {url}: {exc}"
            ) from exc

        content = _extract_content(data)
        return _AIMessage(content)

    def __repr__(self) -> str:
        return (
            f"LocalLLM(api_base={self.api_base!r}, model={self.model!r}, "
            f"temperature={self.temperature})"
        )

def _extract_content(data: dict) -> str:
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(
            f"llama-server returned no choices: {json.dumps(data)[:200]}"
        )

    content = choices[0].get("message", {}).get("content")
    if isinstance(content, str):
        return content
    return ""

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
    logger.info("[locallm_provider] Discovered model: %s", model_id)
    return model_id

def get_llm(
    host: str | None = None,
    port: int | None = None,
    api_base: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    system_prompt: str | None = _DEFAULT_SYSTEM_PROMPT,
    check_health: bool = True,
    timeout: float = 600.0,
    **kwargs: Any,
) -> LocalLLM:
    import socket

    temperature = (
        temperature if temperature is not None
        else float(os.environ.get("LOCALLM_TEMPERATURE", _DEFAULT_TEMPERATURE))
    )
    max_tokens = (
        max_tokens if max_tokens is not None
        else int(os.environ.get("LOCALLM_MAX_TOKENS", _DEFAULT_MAX_TOKENS))
    )

    if api_base:
        api_base = api_base.rstrip("/")
    else:
        _host = host or os.environ.get("LOCALLM_HOST", _DEFAULT_HOST)
        _port = port or int(os.environ.get("LOCALLM_PORT", _DEFAULT_PORT))
        api_base = f"http://{_host}:{_port}"

    if check_health:
        try:
            _check_server(api_base)
        except ConnectionError as first_err:
            _host_part = api_base.split("//", 1)[-1].split(":")[0]
            if _host_part in ("localhost", "127.0.0.1"):
                fqdn = socket.getfqdn()
                _port_part = api_base.rsplit(":", 1)[-1]
                alt_base = f"http://{fqdn}:{_port_part}"
                logger.info(
                    "[locallm_provider] localhost failed; trying FQDN %s", fqdn
                )
                try:
                    _check_server(alt_base)
                    api_base = alt_base
                    logger.info(
                        "[locallm_provider] connected via FQDN: %s", api_base
                    )
                except ConnectionError:
                    raise first_err
            else:
                raise

    model = model or os.environ.get("LOCALLM_MODEL") or _discover_model(api_base)

    logger.info(
        "[locallm_provider] Connecting: api_base=%s model=%s temperature=%s max_tokens=%s",
        api_base, model, temperature, max_tokens,
    )

    return LocalLLM(
        api_base=api_base,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        timeout=timeout,
    )
