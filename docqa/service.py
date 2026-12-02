from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from typing import AsyncIterator, Iterable

from llama_index.core.llms import LLM
from llama_index.core.workflow import StopEvent

from docqa.config import Settings
from docqa.knowledge import DocumentKnowledgeBase
from docqa.models import (
    DocumentPreview,
    IngestionResult,
    KnowledgeStatus,
    QAResult,
)
from docqa.workflow import DocumentQAWorkflow


class DocumentQAService:
    """Application service that owns indexing, workflow runs, and sessions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm: LLM | None = None
        self._conversations: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._conversation_lock = asyncio.Lock()

        if settings.llm_enabled:
            from llama_index.embeddings.openai import OpenAIEmbedding
            from llama_index.llms.openai import OpenAI
            from llama_index.llms.openai_like import OpenAILike

            if settings.base_url:
                self.llm = OpenAILike(
                    model=settings.llm_model,
                    api_key=settings.api_key,
                    api_base=settings.base_url,
                    temperature=0.1,
                    context_window=settings.llm_context_window,
                    is_chat_model=True,
                    is_function_calling_model=False,
                    max_retries=2,
                    timeout=60,
                )
            else:
                self.llm = OpenAI(
                    model=settings.llm_model,
                    api_key=settings.api_key,
                    temperature=0.1,
                    max_retries=2,
                    timeout=60,
                )

            if settings.embedding_enabled:
                embedding_kwargs: dict = {
                    "model": settings.embedding_model,
                    "api_key": settings.api_key,
                    "max_retries": 2,
                    "timeout": 60,
                }
                if settings.base_url:
                    embedding_kwargs["api_base"] = settings.base_url
                embed_model = OpenAIEmbedding(**embedding_kwargs)
            else:
                embed_model = None
        else:
            embed_model = None

        self.knowledge = DocumentKnowledgeBase(
            settings.docs_dir,
            embed_model=embed_model,
            llm=self.llm,
            storage_dir=(
                settings.storage_dir
                or settings.docs_dir.parent / ".docqa_index"
            ),
            window_size=settings.window_size,
            candidate_top_k=settings.candidate_top_k,
            similarity_cutoff=settings.similarity_cutoff,
        )

    async def initialize(self) -> KnowledgeStatus:
        await self.knowledge.rebuild()
        return self.status()

    def status(self) -> KnowledgeStatus:
        runtime = self.knowledge.runtime
        return KnowledgeStatus(
            ready=bool(runtime.nodes),
            documents=runtime.document_count,
            chunks=len(runtime.nodes),
            retrieval_mode=runtime.retrieval_mode,
            llm_mode=(
                f"openai-compatible:{self.settings.llm_model}"
                if self.llm is not None
                else "local-extractive"
            ),
            embedding_model=(
                self.settings.embedding_model
                if self.llm is not None and self.settings.embedding_enabled
                else None
            ),
            files=self.knowledge.document_names,
            features=self._feature_names(),
            pipeline_stats=self.knowledge.runtime.pipeline_stats,
            warnings=runtime.warnings,
        )

    def _feature_names(self) -> list[str]:
        features = [
            "SimpleDirectoryReader",
            "IngestionPipeline + Docstore + Cache",
            "SentenceWindowNodeParser",
            "BM25Retriever",
            "Workflow typed events",
        ]
        if self.knowledge.runtime.vector_index is not None:
            features.append("VectorStoreIndex + QueryFusionRetriever")
        if self.llm is not None:
            features.extend(
                [
                    "RouterQueryEngine",
                    "SubQuestionQueryEngine",
                    "CitationQueryEngine",
                    "TreeSummarize",
                ]
            )
        return features

    async def ingest(
        self, files: Iterable[tuple[str, bytes]]
    ) -> IngestionResult:
        runtime, saved_files = await self.knowledge.ingest_files(files)
        status = self.status()
        return IngestionResult(
            **status.model_dump(),
            ingested_files=saved_files,
        )

    async def rebuild(self) -> KnowledgeStatus:
        await self.knowledge.rebuild()
        return self.status()

    async def preview_document(self, file_name: str) -> DocumentPreview:
        preview = await asyncio.to_thread(
            self.knowledge.preview_document,
            file_name,
        )
        return DocumentPreview.model_validate(preview)

    async def ask(
        self,
        question: str,
        session_id: str,
        top_k: int | None = None,
        strategy: str = "multi_query",
    ) -> QAResult:
        history = await self._get_history(session_id)
        result = await self._run(question, history, top_k, strategy)
        await self._append_turn(session_id, question, result.answer)
        return result

    async def stream_sse(
        self,
        question: str,
        session_id: str,
        top_k: int | None = None,
        strategy: str = "multi_query",
    ) -> AsyncIterator[str]:
        history = await self._get_history(session_id)
        workflow = self._new_workflow()
        handler = workflow.run(
            question=question,
            history=history,
            top_k=top_k or self.settings.default_top_k,
            strategy=strategy,
        )
        final_result: QAResult | None = None
        started = time.perf_counter()

        try:
            async for event in handler.stream_events():
                if isinstance(event, StopEvent):
                    result = event.result
                    if isinstance(result, QAResult):
                        result.elapsed_ms = int(
                            (time.perf_counter() - started) * 1000
                        )
                        final_result = result
                    payload = {
                        "event_type": "WorkflowCompleted",
                        "data": (
                            result.model_dump(mode="json")
                            if isinstance(result, QAResult)
                            else result
                        ),
                    }
                    yield self._sse("completed", payload)
                else:
                    payload = {
                        "event_type": type(event).__name__,
                        "data": event.model_dump(mode="json"),
                    }
                    yield self._sse(type(event).__name__, payload)

            if final_result is None:
                result = await handler
                if isinstance(result, QAResult):
                    result.elapsed_ms = int(
                        (time.perf_counter() - started) * 1000
                    )
                    final_result = result

            if final_result is not None:
                await self._append_turn(
                    session_id, question, final_result.answer
                )
        except Exception as exc:
            payload = {
                "event_type": "WorkflowFailed",
                "data": {"error": type(exc).__name__, "message": str(exc)},
            }
            yield self._sse("error", payload)

    async def _run(
        self,
        question: str,
        history: list[dict[str, str]],
        top_k: int | None,
        strategy: str,
    ) -> QAResult:
        started = time.perf_counter()
        workflow = self._new_workflow()
        result = await workflow.run(
            question=question,
            history=history,
            top_k=top_k or self.settings.default_top_k,
            strategy=strategy,
        )
        if not isinstance(result, QAResult):
            raise TypeError("Workflow 返回了非预期结果。")
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    def _new_workflow(self) -> DocumentQAWorkflow:
        return DocumentQAWorkflow(
            self.knowledge,
            llm=self.llm,
            default_top_k=self.settings.default_top_k,
            max_history_turns=self.settings.max_history_turns,
            timeout=self.settings.workflow_timeout,
        )

    async def _get_history(self, session_id: str) -> list[dict[str, str]]:
        async with self._conversation_lock:
            return list(self._conversations[session_id])

    async def _append_turn(
        self, session_id: str, question: str, answer: str
    ) -> None:
        async with self._conversation_lock:
            turns = self._conversations[session_id]
            turns.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            max_messages = self.settings.max_history_turns * 2
            del turns[:-max_messages]

    @staticmethod
    def _sse(event_name: str, payload: dict) -> str:
        return (
            f"event: {event_name}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        )
