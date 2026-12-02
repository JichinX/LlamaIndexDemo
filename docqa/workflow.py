from __future__ import annotations

import re
from typing import Any

from llama_index.core.llms import ChatMessage, LLM
from llama_index.core.schema import MetadataMode
from llama_index.core.workflow import (
    Context,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

from docqa.events import (
    AnswerDrafted,
    NoEvidenceFound,
    ProgressEvent,
    QueryPlanned,
    RetrievedEvidence,
)
from docqa.knowledge import DocumentKnowledgeBase
from docqa.llama_features import run_llama_native_query
from docqa.models import (
    Citation,
    QAResult,
    RAGStrategy,
    RetrievedChunk,
    SearchPlanOutput,
)
from docqa.prompts import ANSWER_PROMPT, SEARCH_PLAN_PROMPT


class DocumentQAWorkflow(Workflow):
    """Event-driven document QA agent."""

    def __init__(
        self,
        knowledge: DocumentKnowledgeBase,
        *,
        llm: LLM | None = None,
        default_top_k: int = 4,
        max_history_turns: int = 6,
        mode: str = "local-extractive",
        **workflow_kwargs: Any,
    ) -> None:
        super().__init__(**workflow_kwargs)
        self.knowledge = knowledge
        self.llm = llm
        self.default_top_k = default_top_k
        self.max_history_turns = max_history_turns
        self.mode = mode

    @step
    async def plan_query(
        self, ctx: Context, ev: StartEvent
    ) -> QueryPlanned | NoEvidenceFound:
        question = str(ev.get("question", "")).strip()
        history = list(ev.get("history", []))[-self.max_history_turns :]
        top_k = int(ev.get("top_k") or self.default_top_k)
        top_k = max(1, min(top_k, 10))
        strategy = str(ev.get("strategy") or RAGStrategy.MULTI_QUERY.value)
        self._progress(ctx, "plan_query", "正在理解问题并生成检索查询")

        if not question:
            event = NoEvidenceFound(
                question=question,
                retrieval_query="",
                reason="问题为空。",
                retrieval_mode=self.knowledge.runtime.retrieval_mode,
                retrieval_queries=[],
                strategy=strategy,
            )
            self._stream(ctx, event)
            return event

        plan_query = self._local_rewrite(question, history)
        planned_variants: list[str] = []
        planner = "local-rule"
        should_use_llm_planner = self.llm is not None and (
            bool(history)
            or strategy
            in {
                RAGStrategy.MULTI_QUERY.value,
                RAGStrategy.PRECISE.value,
            }
        )
        if should_use_llm_planner:
            try:
                history_text = self._format_history(history)
                planned = await self.llm.astructured_predict(
                    SearchPlanOutput,
                    SEARCH_PLAN_PROMPT,
                    history=history_text,
                    question=question,
                )
                if planned.standalone_query.strip():
                    plan_query = planned.standalone_query.strip()
                    planner = "llm-structured"
                planned_variants = planned.query_variants
            except Exception:
                planner = "local-fallback"

        retrieval_queries = self._build_retrieval_queries(
            plan_query,
            planned_variants,
            strategy,
        )
        event = QueryPlanned(
            question=question,
            retrieval_query=plan_query,
            retrieval_queries=retrieval_queries,
            top_k=top_k,
            history=history,
            planner=planner,
            strategy=strategy,
            attempt=1,
        )
        self._stream(ctx, event)
        return event

    @step
    async def retrieve_evidence(
        self, ctx: Context, ev: QueryPlanned
    ) -> RetrievedEvidence | NoEvidenceFound | AnswerDrafted:
        if ev.strategy == RAGStrategy.NATIVE.value:
            native = await self._native_answer(ctx, ev)
            if native is not None:
                return native

        self._progress(
            ctx,
            "retrieve_evidence",
            f"正在执行 {ev.strategy} RAG（{len(ev.retrieval_queries)} 个查询）",
        )
        retrieval_strategy = (
            RAGStrategy.PRECISE.value
            if ev.strategy == RAGStrategy.NATIVE.value
            else ev.strategy
        )
        retrieved = await self.knowledge.retrieve_many(
            ev.retrieval_queries or [ev.retrieval_query],
            ev.top_k,
            strategy=retrieval_strategy,
        )
        if isinstance(retrieved, NoEvidenceFound):
            retrieved.question = ev.question
            self._stream(ctx, retrieved)
            return retrieved

        event = RetrievedEvidence(
            question=ev.question,
            retrieval_query=ev.retrieval_query,
            retrieval_queries=ev.retrieval_queries,
            top_k=ev.top_k,
            history=ev.history,
            evidence=retrieved.evidence,
            retrieval_mode=retrieved.retrieval_mode,
            strategy=ev.strategy,
            diagnostics={"planner": ev.planner},
            attempt=ev.attempt,
        )
        self._stream(ctx, event)
        return event

    @step
    async def draft_answer(self, ctx: Context, ev: RetrievedEvidence) -> AnswerDrafted:
        self._progress(
            ctx,
            "draft_answer",
            f"正在基于 {len(ev.evidence)} 条证据组织答案",
        )
        if self.llm is None:
            answer = self._extractive_answer(ev.question, ev.evidence)
            mode = "local-extractive"
        else:
            try:
                answer = await self._llm_answer(ev)
                if not answer.strip():
                    raise ValueError("LLM 返回了空答案。")
                mode = "llm-grounded"
            except Exception as exc:
                self._progress(
                    ctx,
                    "draft_answer",
                    f"LLM 调用失败，已降级为抽取式回答：{type(exc).__name__}",
                )
                answer = self._extractive_answer(ev.question, ev.evidence)
                mode = "local-fallback"

        answer, citation_ids = self._normalize_citations(answer, ev.evidence)
        answer = self._remove_invalid_citation_markers(answer, len(ev.evidence))
        citation_ids = self._valid_citation_ids(answer, len(ev.evidence))
        if citation_ids:
            answer = self._prune_citations(answer, ev.evidence)
            citation_ids = self._valid_citation_ids(answer, len(ev.evidence))
        if ev.attempt >= 2:
            if not citation_ids:
                answer = self._append_references(answer, ev.evidence)
                citation_ids = list(range(1, min(len(ev.evidence), 3) + 1))

        by_id = {item.citation_id: item for item in ev.evidence}
        citations = [
            self._to_citation(by_id[citation_id], answer)
            for citation_id in citation_ids
            if citation_id in by_id
        ]
        event = AnswerDrafted(
            question=ev.question,
            retrieval_query=ev.retrieval_query,
            retrieval_queries=ev.retrieval_queries,
            top_k=ev.top_k,
            history=ev.history,
            evidence=ev.evidence,
            retrieval_mode=ev.retrieval_mode,
            strategy=ev.strategy,
            answer=answer.strip(),
            citations=citations,
            mode=mode,
            diagnostics={"planner": "see-events", "strategy": ev.strategy},
            attempt=ev.attempt,
        )
        self._stream(ctx, event)
        return event

    @step
    async def review_answer(
        self, ctx: Context, ev: AnswerDrafted
    ) -> QueryPlanned | StopEvent:
        self._progress(ctx, "review_answer", "正在审校答案中的证据引用")
        cited_ids = self._valid_citation_ids(ev.answer, len(ev.evidence))
        has_invalid_ids = bool(
            self._all_citation_markers(ev.answer)
            - set(range(1, len(ev.evidence) + 1))
        )
        can_retry = ev.attempt < 2 and not cited_ids
        if can_retry:
            retry = QueryPlanned(
                question=ev.question,
                retrieval_query=ev.retrieval_query,
                retrieval_queries=ev.retrieval_queries,
                top_k=min(ev.top_k + 2, 10),
                history=ev.history,
                planner="citation-review-retry",
                strategy=ev.strategy,
                attempt=2,
            )
            self._stream(ctx, retry)
            return retry

        diagnostics = {
            **ev.diagnostics,
            "planner": "see-events",
            "citation_ids": cited_ids,
            "retry_reason": "missing-citation" if not cited_ids else None,
            "had_invalid_citation": has_invalid_ids,
        }
        result = QAResult(
            question=ev.question,
            answer=ev.answer,
            citations=ev.citations,
            mode=ev.mode,
            retrieval_mode=ev.retrieval_mode,
            plan_query=ev.retrieval_query,
            strategy=ev.strategy,
            retrieval_queries=ev.retrieval_queries,
            attempts=ev.attempt,
            diagnostics=diagnostics,
        )
        self._progress(ctx, "complete", "文档问答 Workflow 已完成")
        return StopEvent(result=result)

    @step
    async def handle_no_evidence(
        self, ctx: Context, ev: NoEvidenceFound
    ) -> StopEvent:
        result = QAResult(
            question=ev.question,
            answer=(
                "当前文档中没有找到足够证据来回答这个问题。"
                "可以换一种问法，或先上传相关文档。"
            ),
            mode="abstain",
            retrieval_mode=ev.retrieval_mode,
            plan_query=ev.retrieval_query,
            strategy=ev.strategy,
            retrieval_queries=ev.retrieval_queries,
            diagnostics={"reason": ev.reason},
        )
        self._progress(ctx, "abstain", f"无可用证据：{ev.reason}")
        return StopEvent(result=result)

    async def _llm_answer(self, ev: RetrievedEvidence) -> str:
        assert self.llm is not None
        contexts = []
        for item in ev.evidence:
            page = f"，页码 {item.page_label}" if item.page_label else ""
            strict_note = (
                "\n上一轮答案缺少有效引用；本轮每个结论都必须引用资料编号。"
                if ev.attempt >= 2
                else ""
            )
            contexts.append(
                f"[{item.citation_id}] 来源：{item.file_name}{page}{strict_note}\n"
                f"{item.content}"
            )
        prompt = ANSWER_PROMPT.format(
            history=self._format_history(ev.history),
            question=ev.question,
            retrieval_query=ev.retrieval_query,
            context="\n\n".join(contexts),
        )
        response = await self.llm.achat(
            [ChatMessage(role="user", content=prompt)]
        )
        content = response.message.content
        if isinstance(content, str):
            return content
        return "".join(
            getattr(block, "text", "") for block in response.message.blocks
        )

    async def _native_answer(
        self, ctx: Context, ev: QueryPlanned
    ) -> AnswerDrafted | None:
        runtime = self.knowledge.runtime
        if (
            self.llm is None
            or runtime.bm25_retriever is None
            or not runtime.nodes
        ):
            self._progress(
                ctx,
                "native_query",
                "LLM 不可用，LlamaIndex 原生模式降级为精准 RAG",
            )
            return None

        try:
            native = await run_llama_native_query(
                ev.question,
                runtime.nodes,
                runtime.bm25_retriever,
                self.llm,
            )
        except Exception as exc:
            self._progress(
                ctx,
                "native_query",
                f"原生 Query Engine 调用失败，降级为精准 RAG：{type(exc).__name__}",
            )
            return None

        evidence = self._source_nodes_to_evidence(
            native.response.source_nodes
        )
        if not evidence:
            self._progress(
                ctx,
                "native_query",
                f"{native.engine} 没有返回来源，降级为精准 RAG",
            )
            return None

        answer = str(native.response).strip()
        answer = self._remove_invalid_citation_markers(answer, len(evidence))
        citation_ids = self._valid_citation_ids(answer, len(evidence))
        if citation_ids:
            answer = self._prune_citations(answer, evidence)
            citation_ids = self._valid_citation_ids(answer, len(evidence))
        if not citation_ids:
            answer = self._append_references(answer, evidence)
            citation_ids = list(range(1, min(len(evidence), 3) + 1))

        by_id = {item.citation_id: item for item in evidence}
        citations = [
            self._to_citation(by_id[citation_id], answer)
            for citation_id in citation_ids
            if citation_id in by_id
        ]
        selected_engine = native.details.get("selected_query_engine")
        route_text = (
            f" → {selected_engine}" if selected_engine else ""
        )
        self._progress(
            ctx,
            "native_query",
            f"{native.engine}{route_text} 已生成带来源答案",
        )
        event = AnswerDrafted(
            question=ev.question,
            retrieval_query=ev.retrieval_query,
            retrieval_queries=ev.retrieval_queries,
            top_k=ev.top_k,
            history=ev.history,
            evidence=evidence,
            retrieval_mode=f"llamaindex-native:{native.engine}",
            strategy=ev.strategy,
            answer=answer,
            citations=citations,
            mode="llama-native",
            diagnostics={
                "planner": ev.planner,
                "native_route": native.route,
                "native_engine": native.engine,
                **native.details,
            },
            attempt=ev.attempt,
        )
        self._stream(ctx, event)
        return event

    @staticmethod
    def _source_nodes_to_evidence(source_nodes) -> list[RetrievedChunk]:
        evidence: list[RetrievedChunk] = []
        seen: set[str] = set()
        for source in source_nodes:
            node = source.node
            if node.node_id in seen:
                continue
            seen.add(node.node_id)
            metadata = node.metadata
            file_name = metadata.get("file_name") or metadata.get("filename")
            if not file_name:
                # SubQuestionQueryEngine adds synthesized sub-answer nodes;
                # keep only nodes traceable to the source documents.
                continue
            content = node.get_content(metadata_mode=MetadataMode.NONE).strip()
            if not content:
                continue
            snippet = str(metadata.get("original_text") or content)
            page = metadata.get("page_label") or metadata.get("page")
            evidence.append(
                RetrievedChunk(
                    citation_id=len(evidence) + 1,
                    node_id=node.node_id,
                    file_name=str(file_name),
                    page_label=str(page) if page is not None else None,
                    snippet=re.sub(r"\s+", " ", snippet).strip()[:360],
                    content=content,
                    score=round(float(source.score or 1.0), 4),
                )
            )
        return evidence

    def _extractive_answer(
        self, question: str, evidence: list[RetrievedChunk]
    ) -> str:
        query_terms = self._terms(question)
        candidates: list[tuple[float, str, int]] = []
        for item in evidence:
            sentences = re.split(
                r"(?<=[。！？!?；;])\s*|\n+", item.snippet or item.content
            )
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 4 or sentence.lstrip().startswith("#"):
                    continue
                overlap = len(query_terms & self._terms(sentence))
                position_bonus = 1.0 / (1.0 + len(candidates))
                candidates.append(
                    (overlap + position_bonus, sentence, item.citation_id)
                )

        best = sorted(candidates, key=lambda item: item[0], reverse=True)[:3]
        if not best:
            top = evidence[0]
            return f"文档中的相关内容是：{top.snippet} [{top.citation_id}]"

        lines = ["根据文档内容："]
        seen: set[str] = set()
        for _, sentence, citation_id in best:
            if sentence in seen:
                continue
            seen.add(sentence)
            lines.append(f"- {sentence} [{citation_id}]")
        return "\n".join(lines)

    @classmethod
    def _to_citation(cls, item: RetrievedChunk, answer: str) -> Citation:
        return Citation(
            id=item.citation_id,
            file_name=item.file_name,
            page_label=item.page_label,
            snippet=cls._supporting_excerpt(item, answer),
            score=item.score,
            node_id=item.node_id,
        )

    @classmethod
    def _supporting_excerpt(cls, item: RetrievedChunk, answer: str) -> str:
        target_terms = cls._terms(re.sub(r"\[\d+\]", "", answer))
        source_sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[。！？!?；;])\s*|\n+", item.content
            )
            if sentence.strip()
        ]
        if not target_terms or not source_sentences:
            return item.snippet

        scored = []
        for position, sentence in enumerate(source_sentences):
            overlap = len(target_terms & cls._terms(sentence))
            scored.append((overlap, -position, sentence))
        selected = [
            sentence
            for overlap, _, sentence in sorted(scored, reverse=True)
            if overlap > 0
        ][:3]
        if not selected:
            return item.snippet
        excerpt = " ".join(selected)
        return excerpt[:420].strip()

    @staticmethod
    def _format_history(history: list[dict[str, str]]) -> str:
        if not history:
            return "无"
        role_names = {"user": "用户", "assistant": "助手"}
        return "\n".join(
            f"{role_names.get(item.get('role', ''), item.get('role', ''))}："
            f"{item.get('content', '')}"
            for item in history
        )

    @staticmethod
    def _local_rewrite(question: str, history: list[dict[str, str]]) -> str:
        if not history:
            return question
        follow_up_markers = ("它", "这个", "那个", "上述", "其", "该方案", "这种")
        if len(question) <= 24 and any(marker in question for marker in follow_up_markers):
            previous_question = next(
                (
                    item["content"]
                    for item in reversed(history)
                    if item.get("role") == "user"
                ),
                "",
            )
            if previous_question:
                return f"{previous_question} {question}"
        return question

    @classmethod
    def _build_retrieval_queries(
        cls,
        plan_query: str,
        planned_variants: list[str],
        strategy: str,
    ) -> list[str]:
        if strategy in {
            RAGStrategy.STANDARD.value,
            RAGStrategy.NATIVE.value,
        }:
            return [plan_query]

        variants = [
            query.strip()
            for query in planned_variants
            if query and query.strip() and query.strip() != plan_query
        ]
        if not variants:
            compact = re.sub(
                r"(请问|如何|什么是|是什么|为什么|是否|哪些|怎么|吗|[？?])",
                " ",
                plan_query,
            )
            compact = re.sub(r"\s+", " ", compact).strip()
            if compact and compact != plan_query:
                variants.append(compact)
        return list(dict.fromkeys([plan_query, *variants]))[:4]

    @staticmethod
    def _terms(text: str) -> set[str]:
        normalized = re.sub(r"\s+", "", text.lower())
        english = set(re.findall(r"[a-z0-9_]{2,}", normalized))
        chinese = re.sub(r"[^\u4e00-\u9fff]", "", normalized)
        bigrams = {chinese[index : index + 2] for index in range(len(chinese) - 1)}
        return english | bigrams

    @staticmethod
    def _all_citation_markers(answer: str) -> set[int]:
        return {int(match) for match in re.findall(r"\[(\d+)\]", answer)}

    @classmethod
    def _valid_citation_ids(cls, answer: str, evidence_count: int) -> list[int]:
        return sorted(
            citation_id
            for citation_id in cls._all_citation_markers(answer)
            if 1 <= citation_id <= evidence_count
        )

    @staticmethod
    def _normalize_citations(
        answer: str, evidence: list[RetrievedChunk]
    ) -> tuple[str, list[int]]:
        valid = {
            int(match)
            for match in re.findall(r"\[(\d+)\]", answer)
            if 1 <= int(match) <= len(evidence)
        }
        return answer, sorted(valid)

    @staticmethod
    def _remove_invalid_citation_markers(
        answer: str, evidence_count: int
    ) -> str:
        return re.sub(
            r"\[(\d+)\]",
            lambda match: match.group(0)
            if 1 <= int(match.group(1)) <= evidence_count
            else "",
            answer,
        )

    @staticmethod
    def _append_references(
        answer: str, evidence: list[RetrievedChunk]
    ) -> str:
        references = " ".join(
            f"[{item.citation_id}] {item.file_name}" for item in evidence[:3]
        )
        return f"{answer.rstrip()}\n\n参考来源：{references}"

    @classmethod
    def _prune_citations(
        cls, answer: str, evidence: list[RetrievedChunk]
    ) -> str:
        """Remove citations that do not have meaningful overlap with the sentence."""

        by_id = {item.citation_id: item for item in evidence}
        parts = re.split(r"(?<=[。！？!?；;])|\n", answer)
        processed: list[str] = []
        for part in parts:
            marker_ids = [
                int(match)
                for match in re.findall(r"\[(\d+)\]", part)
                if int(match) in by_id
            ]
            if not marker_ids:
                processed.append(part)
                continue

            sentence_terms = cls._terms(re.sub(r"\[\d+\]", "", part))
            scores: dict[int, float] = {}
            for citation_id in dict.fromkeys(marker_ids):
                source_terms = cls._terms(by_id[citation_id].snippet)
                overlap = len(sentence_terms & source_terms)
                scores[citation_id] = overlap / max(1, len(sentence_terms))

            best_score = max(scores.values(), default=0.0)
            threshold = max(0.08, best_score * 0.6)
            ranked = sorted(
                scores, key=lambda citation_id: scores[citation_id], reverse=True
            )
            keep = [
                citation_id
                for citation_id in ranked
                if scores[citation_id] >= threshold and scores[citation_id] > 0
            ][:2]
            if not keep:
                keep = ranked[:1]

            part = re.sub(
                r"\[(\d+)\]",
                lambda match: (
                    match.group(0)
                    if int(match.group(1)) in keep
                    else ""
                ),
                part,
            )
            processed.append(part)
        return "".join(processed)

    @staticmethod
    def _progress(ctx: Context, step: str, message: str) -> None:
        ctx.write_event_to_stream(
            ProgressEvent(step=step, message=message)
        )

    @staticmethod
    def _stream(ctx: Context, event: Any) -> None:
        ctx.write_event_to_stream(event)
