"""
Pydantic request and response models for the RAG FastAPI endpoints.

These schemas match the contract returned by app.rag.ask():
  question, top_k, status, answer, sources, retrieved_chunks,
  answer_model, elapsed_ms
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """Incoming payload for a RAG question."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User question. Must be non-empty and at most 2000 characters.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of chunks to retrieve (1 to 10).",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class SourceReference(BaseModel):
    """A cited chunk used to support the generated answer."""

    chunk_id: str
    source: str


class RetrievedChunk(BaseModel):
    """One chunk returned by semantic search, including similarity scores."""

    rank: int
    chunk_id: str
    source: str
    text: str
    cosine_distance: float
    cosine_similarity: float


class AskResponse(BaseModel):
    """Complete RAG response returned by app.rag.ask()."""

    question: str
    top_k: int
    status: Literal["answered", "insufficient_context"]
    answer: str
    sources: list[SourceReference]
    retrieved_chunks: list[RetrievedChunk]
    answer_model: str | None
    elapsed_ms: float
