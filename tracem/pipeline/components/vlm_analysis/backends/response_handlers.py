class BaseResponseHandler:
    def extract(self, raw) -> str:
        raise NotImplementedError


class AnthropicResponseHandler(BaseResponseHandler):
    def extract(self, raw) -> str:
        return next(block.text for block in raw.content if block.type == "text")


class VertexGeminiResponseHandler(BaseResponseHandler):
    def extract(self, raw) -> str:
        return (raw.text or "").strip()


class HuggingFaceResponseHandler(BaseResponseHandler):
    def extract(self, raw) -> str:
        return raw.strip() if isinstance(raw, str) else str(raw)


class OllamaResponseHandler(BaseResponseHandler):
    def extract(self, raw) -> str:
        # ollama.ChatResponse exposes .message.content; fall back to dict access
        try:
            content = raw.message.content
        except AttributeError:
            content = raw.get("message", {}).get("content", "")
        return content.strip() if content else ""


class OpenAIResponseHandler(BaseResponseHandler):
    def extract(self, raw) -> str:
        content = raw.choices[0].message.content
        return content.strip() if content else ""


def build_response_handler(cfg: dict) -> BaseResponseHandler:
    key = cfg.get("response_handler") or cfg.get("family")
    if key == "anthropic_claude":
        return AnthropicResponseHandler()
    if key == "vertex_gemini":
        return VertexGeminiResponseHandler()
    if key in {"qwen2_5_vl", "mllama_vision"}:
        return HuggingFaceResponseHandler()
    if key == "ollama":
        return OllamaResponseHandler()
    if key in {"openai", "openai_compatible"}:
        return OpenAIResponseHandler()
    raise ValueError(f"No response handler for family/key: {key!r}")
