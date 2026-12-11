import os
import ipaddress
from urllib.parse import urlparse
from typing import List

from .message_handlers import build_message_handler
from .response_handlers import build_response_handler


def local_ollama_host(host: str | None = None) -> str:
    """Resolve an existing loopback Ollama endpoint; never start a server."""
    host = host or os.environ.get("TRACEM_OLLAMA_HOST") or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    parsed = urlparse(host)
    hostname = parsed.hostname
    try:
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname or "").is_loopback
    except ValueError:
        loopback = False
    if parsed.scheme not in {"http", "https"} or not loopback or parsed.username or parsed.password:
        raise ValueError("Ollama host must be a local http(s) URL (localhost or a loopback IP)")
    return host


class BaseVLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.msg_handler = build_message_handler(cfg)
        self.resp_handler = build_response_handler(cfg)
        self.last_usage = None

    def generate(self, prompt: str, image_paths: List[str], generation_overrides: dict | None = None) -> str:
        raise NotImplementedError


class OllamaBackend(BaseVLM):
    """Runs any Ollama-served vision model via the ollama Python client.

    Requires: pip install ollama
    Ollama must be running locally (or at the configured host).

    Config keys:
      host            Ollama server URL. If absent, host_env is used.
      host_env        Environment variable containing the Ollama server URL.
      model_id        Ollama model tag, e.g. gemma4:latest
      keep_alive      How long Ollama keeps the model loaded after each
                      request. Use -1 for indefinite, 0 to unload immediately,
                      or a duration string like "5m". Default: -1 (keep loaded
                      for the duration of the benchmark run).
      No other loaded models are inspected or evicted.
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        try:
            import ollama as _ollama
        except ImportError as exc:
            raise RuntimeError(
                "ollama package is required for OllamaBackend. "
                "Install with: pip install ollama"
            ) from exc
        host = local_ollama_host(cfg.get("host") or os.environ.get(cfg.get("host_env", "TRACEM_OLLAMA_HOST")))
        self._client = _ollama.Client(host=host)
        self.model_id = cfg["model_id"]
        self._keep_alive = cfg.get("keep_alive", -1)
        # think=False disables the internal reasoning trace for Qwen3/Gemma4
        # thinking models. Leave as None to let Ollama use the model default.
        think_cfg = cfg.get("think")
        self._think = bool(think_cfg) if think_cfg is not None else None


    def generate(self, prompt: str, image_paths: List[str], generation_overrides: dict | None = None) -> str:
        messages = self.msg_handler.format(prompt, image_paths)
        generation_overrides = generation_overrides or {}
        options = {
            "temperature": float(generation_overrides.get("temperature", self.cfg.get("temperature", 0.1))),
            "top_p": float(generation_overrides.get("top_p", self.cfg.get("top_p", 0.9))),
            "num_predict": int(generation_overrides.get("max_new_tokens", self.cfg.get("max_new_tokens", 8192))),
        }
        chat_kwargs = {
            "model": self.model_id,
            "messages": messages,
            "options": options,
            "keep_alive": self._keep_alive,
        }
        if self._think is not None:
            chat_kwargs["think"] = self._think
        raw = self._client.chat(**chat_kwargs)
        return self.resp_handler.extract(raw)


def build_vlm(cfg: dict) -> BaseVLM:
    """Construct the vision-language backend named by the config.

    Only the Ollama family is published: it is what the reported results used,
    and it keeps the dependency surface to one client library. The internal
    version also carried Vertex, OpenAI, Anthropic and two local HuggingFace
    backends, which pulled in four more SDKs for no reproduction benefit. To add
    one back, subclass BaseVLM and register it here.
    """
    family = cfg.get("family")
    if family == "ollama":
        return OllamaBackend(cfg)
    raise ValueError(
        f"Unsupported VLM family: {family!r}. This release ships the 'ollama' "
        "family only; see build_vlm() to add another.")
