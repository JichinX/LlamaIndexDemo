from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Sequence

from llama_index.core import SummaryIndex
from llama_index.core.base.response.schema import RESPONSE_TYPE
from llama_index.core.llms import LLM
from llama_index.core.prompts import PromptTemplate
from llama_index.core.prompts.mixin import PromptDictType
from llama_index.core.query_engine import (
    CitationQueryEngine,
    RouterQueryEngine,
    SubQuestionQueryEngine,
)
from llama_index.core.question_gen.types import (
    BaseQuestionGenerator,
    SubQuestion,
    SubQuestionList,
)
from llama_index.core.response_synthesizers import TreeSummarize
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.schema import BaseNode, QueryBundle
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool
from llama_index.core.tools.types import ToolMetadata
from llama_index.retrievers.bm25 import BM25Retriever


SUB_QUESTION_PROMPT = PromptTemplate(
    """
你负责把复杂文档问题拆成最多 3 个可独立回答的子问题。
只能从给定 query engine tools 中选择工具，并保持 sub_question 为中文完整问题。

可用工具：
{tool_context}

用户问题：
{query}
"""
)


@dataclass(slots=True)
class NativeQueryResult:
    response: RESPONSE_TYPE
    route: str
    engine: str
    details: dict = field(default_factory=dict)


class LlamaIndexSubQuestionGenerator(BaseQuestionGenerator):
    """LlamaIndex question generator backed by the configured chat model."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.sub_question_prompt = SUB_QUESTION_PROMPT

    def _get_prompts(self) -> PromptDictType:
        return {"sub_question_prompt": self.sub_question_prompt}

    def _update_prompts(self, prompts_dict: PromptDictType) -> None:
        prompt = prompts_dict.get("sub_question_prompt")
        if prompt is not None:
            self.sub_question_prompt = prompt

    def generate(
        self, tools: Sequence[ToolMetadata], query: QueryBundle
    ) -> list[SubQuestion]:
        return asyncio.run(self.agenerate(tools, query))

    async def agenerate(
        self, tools: Sequence[ToolMetadata], query: QueryBundle
    ) -> list[SubQuestion]:
        tool_context = "\n".join(
            f"- {tool.name}: {tool.description}" for tool in tools
        )
        generated = await self.llm.astructured_predict(
            SubQuestionList,
            self.sub_question_prompt,
            tool_context=tool_context,
            query=query.query_str,
        )
        valid_tools = {tool.name for tool in tools}
        questions = [
            item
            for item in generated.items
            if item.sub_question.strip() and item.tool_name in valid_tools
        ][:3]
        if questions:
            return questions
        fallback_tool = (
            "specific"
            if "specific" in valid_tools
            else next(iter(valid_tools))
        )
        return [
            SubQuestion(
                sub_question=query.query_str,
                tool_name=fallback_tool,
            )
        ]


def is_complex_question(question: str) -> bool:
    markers = (
        "分别",
        "比较",
        "对比",
        "区别",
        "差异",
        "以及",
        "同时",
        "各自",
        "哪些方面",
    )
    clauses = len(re.findall(r"[？?。；;]|并且|而且|另外", question))
    return any(marker in question for marker in markers) or clauses >= 2


async def run_llama_native_query(
    question: str,
    nodes: list[BaseNode],
    bm25_retriever: BM25Retriever,
    llm: LLM,
) -> NativeQueryResult:
    """Run LlamaIndex-native query engines over the current node set."""

    synthesizer = TreeSummarize(llm=llm)
    citation_engine = CitationQueryEngine(
        retriever=bm25_retriever,
        llm=llm,
        response_synthesizer=synthesizer,
    )
    summary_engine = SummaryIndex(nodes=nodes).as_query_engine(
        llm=llm,
        response_mode=ResponseMode.TREE_SUMMARIZE,
    )
    tools = [
        QueryEngineTool.from_defaults(
            query_engine=summary_engine,
            name="overview",
            description="用于概括全文、主题总结、整体流程和跨章节总览。",
        ),
        QueryEngineTool.from_defaults(
            query_engine=citation_engine,
            name="specific",
            description="用于查询具体事实、机制、数字、条件和需要引用的细节。",
        ),
    ]

    if is_complex_question(question):
        sub_question_engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            llm=llm,
            question_gen=LlamaIndexSubQuestionGenerator(llm),
            response_synthesizer=TreeSummarize(llm=llm),
            use_async=True,
            verbose=False,
        )
        response = await sub_question_engine.aquery(question)
        return NativeQueryResult(
            response=response,
            route="complex-subquestions",
            engine="SubQuestionQueryEngine",
            details={
                "components": [
                    "SubQuestionQueryEngine",
                    "CitationQueryEngine",
                    "SummaryIndex",
                    "TreeSummarize",
                ],
                "query_engine_tools": [tool.metadata.name for tool in tools],
            },
        )

    router = RouterQueryEngine.from_defaults(
        query_engine_tools=tools,
        llm=llm,
        selector=LLMSingleSelector.from_defaults(llm=llm),
        select_multi=False,
    )
    response = await router.aquery(question)
    selected_tool = _selected_tool_name(response, tools)
    return NativeQueryResult(
        response=response,
        route="single-query-engine",
        engine="RouterQueryEngine",
        details={
            "components": [
                "RouterQueryEngine",
                "LLMSingleSelector",
                "CitationQueryEngine",
                "SummaryIndex",
                "TreeSummarize",
            ],
            "selected_query_engine": selected_tool,
            "query_engine_tools": [tool.metadata.name for tool in tools],
        },
    )


def _selected_tool_name(
    response: RESPONSE_TYPE,
    tools: list[QueryEngineTool],
) -> str:
    metadata = getattr(response, "metadata", {}) or {}
    selector_result = metadata.get("selector_result")
    selections = getattr(selector_result, "selections", None) or []
    if selections:
        index = int(selections[0].index)
        if 0 <= index < len(tools):
            return tools[index].metadata.name
    return "unknown"
