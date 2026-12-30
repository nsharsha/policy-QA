"""Response and model-output schemas."""
import re
from typing import Literal

from pydantic import BaseModel, field_validator

SECTION_ID = re.compile(r"301-\d+\.\d+")


class LLMOutput(BaseModel):
    """What the model is asked to return (parsed leniently: small models vary the citation format)."""
    answer: str | None = None
    citations: list[str] = []
    confidence: Literal["high", "medium", "low"] | None = None
    refused: bool = False
    reason: str | None = None

    @field_validator("citations", mode="before")
    @classmethod
    def _normalise_ids(cls, v):
        # accept "301-11.17", "[41 CFR 301-11.17]" or "41 CFR 301-11.17" and keep the bare section id
        out = []
        for item in v or []:
            m = SECTION_ID.search(str(item))
            if m and m.group(0) not in out:
                out.append(m.group(0))
        return out


class Citation(BaseModel):
    citation: str
    section_id: str
    title: str
    score: float
    highlights: list[str] = []
    cited: bool | None = None  # LLM mode only: did the model cite this retrieved section?


class AnswerResult(BaseModel):
    answer: str | None
    mode: Literal["extractive", "llm"]
    refused: bool = False
    refusal_reason: str | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    regulation_version: str
    model: str | None = None
    prompt_version: str | None = None
    citations: list[Citation] = []
    latency_ms: int | None = None
