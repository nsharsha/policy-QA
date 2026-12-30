from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import ingest
from .config import settings
from .llm import LLMError
from .qa import answer
from .retriever import Retriever
from .schemas import AnswerResult

app = FastAPI(title="Travel Regulation QA", version="0.2.0")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(3, ge=1, le=10)
    retrieval_mode: Literal["bm25", "dense", "hybrid"] | None = None


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever(ingest.load())


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(get_retriever().chunks),
            "regulation_version": settings.regulation_version,
            "llm_enabled": bool(settings.llm_base_url)}


@app.post("/ask", response_model=AnswerResult)
def ask(body: Ask):
    """A refusal is a valid answer (HTTP 200, refused=true), not a missing resource."""
    try:
        return answer(get_retriever(), body.question, k=body.k, mode=body.retrieval_mode)
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.get("/sections/{section_id}")
def section(section_id: str):
    parts = [c for c in get_retriever().chunks if c["section_id"] == section_id]
    if not parts:
        raise HTTPException(status_code=404, detail="unknown section")
    return {"citation": parts[0]["citation"], "title": parts[0]["title"],
            "text": " ".join(c["text"] for c in parts), "regulation_version": settings.regulation_version}
