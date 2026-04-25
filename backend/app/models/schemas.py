from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    source: str
    score: float | None = None
    text_preview: str


class RetrievedChunk(BaseModel):
    text: str
    source: str
    score: float

    def to_source(self) -> SourceChunk:
        preview = self.text[:180].strip()
        return SourceChunk(source=self.source, score=self.score, text_preview=preview)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    model: str | None = Field(default=None, description="Ollama model name such as mistral or llama3.")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    system_prompt: str | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    top_k: int = Field(default=4, ge=1, le=10)
    history_limit: int = Field(default=10, ge=0, le=50)


class ChatResponse(BaseModel):
    response: str
    model: str
    sources: list[SourceChunk]
    session_id: str
    elapsed_ms: int


class ModelListResponse(BaseModel):
    models: list[str]
    default_model: str


class StreamChunk(BaseModel):
    type: Literal["token", "done", "error"]
    content: str
    model: str


class TrainResponse(BaseModel):
    status: str
    chunks_added: int
    source: str


class ResetResponse(BaseModel):
    status: str
    message: str


class WorkflowRequest(BaseModel):
    message: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkflowResponse(BaseModel):
    detected_intent: str
    status: str
    details: str
    executed_action: dict[str, Any]


class ErrorResponse(BaseModel):
    detail: str
