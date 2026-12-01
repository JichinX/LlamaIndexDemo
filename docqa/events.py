from __future__ import annotations

from typing import Any

from llama_index.core.workflow import Event
from pydantic import Field

from docqa.models import Citation, RetrievedChunk


class ProgressEvent(Event):
    step: str
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)


class QueryPlanned(Event):
    question: str
    retrieval_query: str
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    planner: str = "local"
    attempt: int = 1


class RetrievedEvidence(Event):
    question: str
    retrieval_query: str
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str = "bm25"
    attempt: int = 1


class NoEvidenceFound(Event):
    question: str
    retrieval_query: str
    reason: str
    retrieval_mode: str


class AnswerDrafted(Event):
    question: str
    retrieval_query: str
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    mode: str
    attempt: int = 1
