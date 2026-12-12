"""Thin wrapper around the OpenAI-compatible endpoint (LiteLLM) given in the env."""

from __future__ import annotations

import json
import logging
import os
import re

from openai import OpenAI

log = logging.getLogger(__name__)

CHAT_MODEL = "claude-haiku-5.5"
# Generous output budget: the model may spend tokens before writing its answer, and a
# small limit produced empty or cut-off JSON in testing.
MAX_OUTPUT_TOKENS = 3000

_client: OpenAI | None = None


class BadModelOutput(ValueError):
    """The model answered, but not with a usable JSON object."""


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "missing"),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=0,
        )
    return _client


def extract_json(text: str) -> dict:
    """Parse the first JSON object in the model output (tolerates ``` fences and chatter)."""
    text = (text or "").strip()
    if not text:
        raise BadModelOutput("empty output")
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise BadModelOutput(f"no JSON object in output: {text[:120]!r}")
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise BadModelOutput(f"invalid JSON ({e}): {text[:120]!r}")
    if not isinstance(obj, dict):
        raise BadModelOutput("JSON is not an object")
    return obj


def _content_text(message) -> str:
    content = message.content
    if isinstance(content, list):  # some proxies return content blocks
        content = "".join(
            (b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "")) for b in content
        )
    return content or ""


def chat_json(system: str, messages: list[dict], timeout: float = 22.0) -> dict:
    resp = get_client().with_options(timeout=timeout).chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, *messages],
        temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    choice = resp.choices[0]
    text = _content_text(choice.message)
    try:
        return extract_json(text)
    except BadModelOutput as e:
        log.warning("unusable model output (finish_reason=%s, chars=%d): %s",
                    choice.finish_reason, len(text), e)
        raise
