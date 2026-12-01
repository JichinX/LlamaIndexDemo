from __future__ import annotations

from pathlib import Path

import pytest

from docqa.config import Settings
from docqa.events import AnswerDrafted, ProgressEvent, QueryPlanned, RetrievedEvidence
from docqa.models import RetrievedChunk
from docqa.service import DocumentQAService
from docqa.workflow import DocumentQAWorkflow


SAMPLE_TEXT = """
# Workflows 指南

LlamaIndex Workflows 是事件驱动的编排框架。每个 step 接收 typed event，并返回下一种 event。
查询规划步骤会把用户问题改写为独立的检索查询。
证据检索步骤使用 SentenceWindowNodeParser，并通过引用编号返回原文来源。
如果没有检索到证据，Agent 会明确拒答。
"""


def make_settings(docs_dir: Path) -> Settings:
    return Settings(
        docs_dir=docs_dir,
        api_key=None,
        default_top_k=4,
        candidate_top_k=8,
        workflow_timeout=30,
    )


@pytest.mark.asyncio
async def test_workflow_answers_with_citation(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(SAMPLE_TEXT, encoding="utf-8")
    service = DocumentQAService(make_settings(docs_dir))
    await service.initialize()

    result = await service.ask("Workflows 如何编排 step？", "test-session")

    assert result.mode == "local-extractive"
    assert result.citations
    assert "[" in result.answer
    assert result.retrieval_mode == "bm25"


@pytest.mark.asyncio
async def test_workflow_abstains_without_documents(tmp_path: Path) -> None:
    service = DocumentQAService(make_settings(tmp_path / "empty-docs"))
    await service.initialize()

    result = await service.ask("不存在的文档说了什么？", "empty")

    assert result.mode == "abstain"
    assert not result.citations
    assert "没有找到足够证据" in result.answer


@pytest.mark.asyncio
async def test_workflow_abstains_for_unrelated_question(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(SAMPLE_TEXT, encoding="utf-8")
    service = DocumentQAService(make_settings(docs_dir))
    await service.initialize()

    result = await service.ask("量子引力如何统一？", "unrelated")

    assert result.mode == "abstain"
    assert not result.citations


@pytest.mark.asyncio
async def test_workflow_streams_typed_events(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(SAMPLE_TEXT, encoding="utf-8")
    service = DocumentQAService(make_settings(docs_dir))
    await service.initialize()
    workflow = DocumentQAWorkflow(
        service.knowledge,
        llm=None,
        default_top_k=4,
        timeout=30,
    )

    handler = workflow.run(
        question="没有证据时 Agent 如何处理？",
        history=[],
        top_k=4,
    )
    events = [event async for event in handler.stream_events()]
    await handler

    assert any(isinstance(event, ProgressEvent) for event in events)
    assert any(isinstance(event, QueryPlanned) for event in events)
    assert any(isinstance(event, RetrievedEvidence) for event in events)
    assert any(isinstance(event, AnswerDrafted) for event in events)


@pytest.mark.asyncio
async def test_upload_rebuilds_index(tmp_path: Path) -> None:
    service = DocumentQAService(make_settings(tmp_path / "docs"))
    await service.initialize()

    result = await service.ingest(
        [("new-guide.txt", "引用审校会验证答案中的编号。".encode("utf-8"))]
    )

    assert result.ready
    assert result.documents == 1
    assert result.ingested_files == ["new-guide.txt"]


def test_deepseek_model_uses_openai_compatible_adapter(tmp_path: Path) -> None:
    service = DocumentQAService(
        Settings(
            docs_dir=tmp_path,
            api_key="not-used-in-this-test",
            base_url="https://api.deepseek.com",
            llm_model="deepseek-flash",
            embedding_enabled=False,
        )
    )

    assert type(service.llm).__name__ == "OpenAILike"


def test_citation_excerpt_selects_supporting_window_facts() -> None:
    evidence = RetrievedChunk(
        citation_id=1,
        node_id="node-1",
        file_name="product.md",
        snippet="Atlas 2.4 的默认数据保留期为 30 天。",
        content=(
            "# Atlas 2.4 产品说明 "
            "Atlas 2.4 于 2026-09-15 正式发布。 "
            "Atlas 2.4 的默认数据保留期为 30 天。 "
            "Atlas 2.4 商业版的服务等级协议 SLA 为 99.95%。"
        ),
        score=1.0,
    )
    answer = (
        "发布日期是 2026-09-15，默认保留期为 30 天，"
        "SLA 为 99.95%。[1]"
    )

    excerpt = DocumentQAWorkflow._supporting_excerpt(evidence, answer)

    assert "2026-09-15" in excerpt
    assert "30 天" in excerpt
    assert "99.95%" in excerpt
