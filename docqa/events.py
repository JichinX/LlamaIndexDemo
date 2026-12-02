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
    retrieval_queries: list[str] = Field(default_factory=list)
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    planner: str = "local"
    strategy: str = "multi_query"
    attempt: int = 1


class RetrievedEvidence(Event):
    question: str
    retrieval_query: str
    retrieval_queries: list[str] = Field(default_factory=list)
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str = "bm25"
    strategy: str = "multi_query"
    attempt: int = 1


class NoEvidenceFound(Event):
    question: str
    retrieval_query: str
    reason: str
    retrieval_mode: str
    retrieval_queries: list[str] = Field(default_factory=list)
    strategy: str = "standard"


class AnswerDrafted(Event):
    question: str
    retrieval_query: str
    retrieval_queries: list[str] = Field(default_factory=list)
    top_k: int
    history: list[dict[str, str]] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_mode: str
    strategy: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    mode: str
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    attempt: int = 1
