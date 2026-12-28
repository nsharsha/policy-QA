from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import ingest
from .qa import AS_OF, answer
from .retriever import Retriever

app = FastAPI(title="Travel Regulation QA", version="0.1.0")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(3, ge=1, le=10)


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever(ingest.load())


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(get_retriever().chunks), "regulation_version": AS_OF}


@app.post("/ask")
def ask(body: Ask):
    result = answer(get_retriever(), body.question, k=body.k)
    if result["answer"] is None:
        raise HTTPException(status_code=404, detail=result["reason"])
    return result


@app.get("/sections/{section_id}")
def section(section_id: str):
    parts = [c for c in get_retriever().chunks if c["section_id"] == section_id]
    if not parts:
        raise HTTPException(status_code=404, detail="unknown section")
    return {"citation": parts[0]["citation"], "title": parts[0]["title"],
            "text": " ".join(c["text"] for c in parts), "regulation_version": AS_OF}
