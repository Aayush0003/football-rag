"""Thin wrapper around the Claude Messages API.

The rest of the app only sees LLMResponse (our own small type), so the answer logic can be
tested with a fake and does not depend on SDK response classes.

Request choices:
- Retrieved chunks go in as `document` blocks with citations enabled. Claude then returns
  text blocks that carry the exact quoted text and which document it came from, so
  citations are checked by the API instead of parsed out of free text.
- `fallbacks="default"` (beta server-side-fallback-2026-07-01): if the model declines on a
  safety classifier, the API reruns the request on a fallback model in the same call.
- `output_config.effort` sets how much the model thinks (low is enough for short grounded
  answers; tune it with the eval).
"""

from dataclasses import dataclass, field
from typing import Protocol

import anthropic

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Cite:
    document_index: int  # 0-based position of the document in the request
    cited_text: str


@dataclass
class TextPart:
    text: str
    citations: list[Cite] = field(default_factory=list)


@dataclass
class LLMResponse:
    parts: list[TextPart]
    stop_reason: str | None
    model: str
    input_tokens: int
    output_tokens: int
    request_id: str | None = None
    fallback_used: bool = False
    refusal_category: str | None = None

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts)


class LLM(Protocol):
    def generate(
        self, *, system: str, content: list[dict], model: str, max_tokens: int, effort: str
    ) -> LLMResponse: ...


class LLMNotConfigured(RuntimeError):
    """No Anthropic credentials available."""


class AnthropicLLM:
    def __init__(self, api_key: str | None = None, *, use_fallbacks: bool = True, client=None):
        # With no key, the SDK resolves credentials itself on first use (ANTHROPIC_API_KEY,
        # or an `ant auth login` profile on a developer machine).
        if client is not None:
            self._client = client
        elif api_key:
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            self._client = None
        self.use_fallbacks = use_fallbacks

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            try:
                self._client = anthropic.Anthropic()
            except anthropic.AnthropicError as exc:  # no credentials found
                raise LLMNotConfigured(str(exc)) from exc
        return self._client

    def request_kwargs(
        self, *, system: str, content: list[dict], model: str, max_tokens: int, effort: str
    ) -> dict:
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": effort},
        }
        if self.use_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def generate(
        self, *, system: str, content: list[dict], model: str, max_tokens: int, effort: str
    ) -> LLMResponse:
        kwargs = self.request_kwargs(
            system=system, content=content, model=model, max_tokens=max_tokens, effort=effort
        )
        try:
            response = self.client.beta.messages.create(**kwargs)
        except TypeError as exc:
            # With no credentials anywhere, the SDK raises this on the first request.
            if "authentication" in str(exc).lower():
                raise LLMNotConfigured(str(exc)) from exc
            raise
        return to_llm_response(response)


def to_llm_response(response) -> LLMResponse:
    """Convert an SDK message into LLMResponse. Reads fields by name and skips block types
    it does not use (thinking, fallback markers), so new API fields do not break it."""
    parts: list[TextPart] = []
    fallback_used = False
    for block in response.content:
        if block.type == "text":
            cites = [
                Cite(int(c.document_index), c.cited_text)
                for c in (getattr(block, "citations", None) or [])
                if getattr(c, "document_index", None) is not None
            ]
            parts.append(TextPart(block.text, cites))
        elif block.type == "fallback":
            fallback_used = True

    iterations = getattr(response.usage, "iterations", None) or []
    fallback_used = fallback_used or any(
        getattr(it, "type", None) == "fallback_message" for it in iterations
    )
    stop_details = getattr(response, "stop_details", None)
    category = (
        getattr(stop_details, "category", None) if response.stop_reason == "refusal" else None
    )
    return LLMResponse(
        parts=parts,
        stop_reason=response.stop_reason,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        request_id=getattr(response, "_request_id", None),
        fallback_used=fallback_used,
        refusal_category=category,
    )
