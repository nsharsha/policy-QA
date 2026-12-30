"""LLM client for any OpenAI-compatible chat endpoint (Ollama, watsonx.ai gateway, vLLM, ...)."""
import json
import re

import httpx
from pydantic import ValidationError

from .config import settings
from .prompts import load_prompt
from .schemas import LLMOutput


class LLMError(RuntimeError):
    """The LLM endpoint could not be reached or returned an error status."""


def build_messages(question, hits, feedback=None):
    ctx = "\n\n".join(f"[{h['citation']}] {h['title']}\n{h['text']}" for h in hits)
    user = f"Context:\n{ctx}\n\nQuestion: {question}"
    if feedback:
        user += f"\n\nYour previous reply was rejected: {feedback}\nReturn corrected JSON only."
    return [{"role": "system", "content": load_prompt(settings.prompt_version)},
            {"role": "user", "content": user}]


def chat(messages, transport=None, model=None):
    """POST /chat/completions with one retry on network errors; returns the message content."""
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    body = {"model": model or settings.llm_model, "temperature": 0, "messages": messages,
            "response_format": {"type": "json_object"}}
    last = None
    for _ in range(2):
        try:
            with httpx.Client(transport=transport, timeout=settings.llm_timeout_s) as c:
                r = c.post(url, headers=headers, json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except (httpx.TransportError, httpx.HTTPStatusError, KeyError, ValueError) as e:
            last = e
    raise LLMError(f"LLM call failed: {type(last).__name__}: {last}")


def extract_json(text):
    """Return the first-`{`..last-`}` JSON object in a model reply as a dict (code fences tolerated), else None."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def parse_output(text):
    """Parse the model reply into LLMOutput; None if it is not valid."""
    data = extract_json(text)
    if data is None:
        return None
    try:
        return LLMOutput.model_validate(data)
    except ValidationError:
        return None


def generate(question, hits, feedback=None, transport=None):
    """Ask the model once (plus one retry if the reply is not valid JSON). Returns LLMOutput."""
    messages = build_messages(question, hits, feedback)
    out = parse_output(chat(messages, transport))
    if out is None:
        messages = build_messages(question, hits, "it was not valid JSON")
        out = parse_output(chat(messages, transport))
    return out or LLMOutput(refused=True, reason="invalid_model_output")
