from __future__ import annotations

import re
from typing import Any

from llama_index.core.llms import ChatMessage, LLM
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
from docqa.models import Citation, QAResult, RetrievedChunk, SearchPlanOutput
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
        self._progress(ctx, "plan_query", "正在理解问题并生成检索查询")

        if not question:
            event = NoEvidenceFound(
                question=question,
                retrieval_query="",
                reason="问题为空。",
                retrieval_mode=self.knowledge.runtime.retrieval_mode,
            )
            self._stream(ctx, event)
            return event

        plan_query = self._local_rewrite(question, history)
        planner = "local-rule"
        if self.llm is not None and history:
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
            except Exception:
                planner = "local-fallback"

        event = QueryPlanned(
            question=question,
            retrieval_query=plan_query,
            top_k=top_k,
            history=history,
            planner=planner,
            attempt=1,
        )
        self._stream(ctx, event)
        return event

    @step
    async def retrieve_evidence(
        self, ctx: Context, ev: QueryPlanned
    ) -> RetrievedEvidence | NoEvidenceFound:
        self._progress(
            ctx,
            "retrieve_evidence",
            f"正在检索文档（run={ev.attempt}，top_k={ev.top_k}）",
        )
        retrieved = await self.knowledge.retrieve(ev.retrieval_query, ev.top_k)
        if isinstance(retrieved, NoEvidenceFound):
            retrieved.question = ev.question
            self._stream(ctx, retrieved)
            return retrieved

        event = RetrievedEvidence(
            question=ev.question,
            retrieval_query=ev.retrieval_query,
            top_k=ev.top_k,
            history=ev.history,
            evidence=retrieved.evidence,
            retrieval_mode=retrieved.retrieval_mode,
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
            top_k=ev.top_k,
            history=ev.history,
            evidence=ev.evidence,
            retrieval_mode=ev.retrieval_mode,
            answer=answer.strip(),
            citations=citations,
            mode=mode,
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
                top_k=min(ev.top_k + 2, 10),
                history=ev.history,
                planner="citation-review-retry",
                attempt=2,
            )
            self._stream(ctx, retry)
            return retry

        diagnostics = {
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
