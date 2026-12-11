import base64
import os
from typing import Any, List


def _infer_mime_type(path: str) -> str:
    suffix = os.path.splitext(path)[1].lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".bmp":
        return "image/bmp"
    return "application/octet-stream"


class BaseMessageHandler:
    def format(self, prompt: str, image_paths: List[str]) -> Any:
        raise NotImplementedError


class AnthropicMessageHandler(BaseMessageHandler):
    def format(self, prompt: str, image_paths: List[str]) -> list:
        content = []
        for path in image_paths:
            with open(path, "rb") as f:
                data = base64.standard_b64encode(f.read()).decode("utf-8")
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _infer_mime_type(path),
                    "data": data,
                },
            })
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]


class VertexGeminiMessageHandler(BaseMessageHandler):
    def format(self, prompt: str, image_paths: List[str]) -> list:
        from google.genai import types
        parts = []
        for path in image_paths:
            with open(path, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(), mime_type=_infer_mime_type(path)))
        parts.append(types.Part.from_text(text=prompt))
        return parts


class HuggingFaceMessageHandler(BaseMessageHandler):
    """Returns (messages_dict, pil_images) for local HuggingFace backends."""

    def format(self, prompt: str, image_paths: List[str]) -> tuple:
        from PIL import Image
        pil_images = []
        for p in image_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Image not found: {p}")
            pil_images.append(Image.open(p).convert("RGB"))
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in pil_images],
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return messages, pil_images


class OllamaMessageHandler(BaseMessageHandler):
    """Returns a messages list for the Ollama Python client chat API.

    Images are read as bytes so the client receives raw binary data regardless
    of which version of the ollama package is installed.
    """

    def format(self, prompt: str, image_paths: List[str]) -> list:
        images = []
        for path in image_paths:
            with open(path, "rb") as f:
                images.append(f.read())
        return [{"role": "user", "content": prompt, "images": images}]


class OpenAIMessageHandler(BaseMessageHandler):
    """Returns a chat.completions messages list with base64 data-URI images."""

    def format(self, prompt: str, image_paths: List[str]) -> list:
        content = []
        for path in image_paths:
            with open(path, "rb") as f:
                data = base64.standard_b64encode(f.read()).decode("utf-8")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{_infer_mime_type(path)};base64,{data}"},
            })
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]


def build_message_handler(cfg: dict) -> BaseMessageHandler:
    key = cfg.get("message_handler") or cfg.get("family")
    if key == "anthropic_claude":
        return AnthropicMessageHandler()
    if key == "vertex_gemini":
        return VertexGeminiMessageHandler()
    if key in {"qwen2_5_vl", "mllama_vision"}:
        return HuggingFaceMessageHandler()
    if key == "ollama":
        return OllamaMessageHandler()
    if key in {"openai", "openai_compatible"}:
        return OpenAIMessageHandler()
    raise ValueError(f"No message handler for family/key: {key!r}")
