from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RAGStrategy(str, Enum):
    STANDARD = "standard"
    MULTI_QUERY = "multi_query"
    PRECISE = "precise"
    NATIVE = "native"


class SearchPlanOutput(BaseModel):
    """Structured output produced by the optional LLM query planner."""

    standalone_query: str = Field(
        min_length=1,
        description="A standalone, searchable version of the user's question.",
    )
    query_variants: list[str] = Field(
        default_factory=list,
        description="Two to four complementary search queries without duplicates.",
    )


class ChatTurn(BaseModel):
    role: str
    content: str


class RetrievedChunk(BaseModel):
    citation_id: int
    node_id: str
    file_name: str
    page_label: str | None = None
    snippet: str
    content: str
    score: float


class Citation(BaseModel):
    id: int
    file_name: str
    page_label: str | None = None
    snippet: str
    score: float
    node_id: str


class QAResult(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    mode: str = "local-extractive"
    retrieval_mode: str = "disabled"
    plan_query: str = ""
    strategy: str = RAGStrategy.STANDARD.value
    retrieval_queries: list[str] = Field(default_factory=list)
    attempts: int = 1
    elapsed_ms: int = 0
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    top_k: int | None = Field(default=None, ge=1, le=10)
    strategy: RAGStrategy = RAGStrategy.MULTI_QUERY


class KnowledgeStatus(BaseModel):
    ready: bool
    documents: int
    chunks: int
    retrieval_mode: str
    llm_mode: str
    embedding_model: str | None = None
    files: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    pipeline_stats: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class IngestionResult(KnowledgeStatus):
    ingested_files: list[str] = Field(default_factory=list)


class DocumentPreview(BaseModel):
    file_name: str
    file_type: str
    size_bytes: int
    content: str
    truncated: bool = False
