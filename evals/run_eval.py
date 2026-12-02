from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llama_index.core.llms import ChatMessage  # noqa: E402

from docqa.config import Settings  # noqa: E402
from docqa.events import AnswerDrafted  # noqa: E402
from docqa.models import QAResult  # noqa: E402
from docqa.service import DocumentQAService  # noqa: E402
from docqa.workflow import DocumentQAWorkflow  # noqa: E402


EVAL_DIR = PROJECT_ROOT / "evals"
DATASET_PATH = EVAL_DIR / "datasets" / "document_qa.json"
DEFAULT_OUTPUT_DIR = EVAL_DIR / "results"


class EvalCase(BaseModel):
    id: str
    category: str
    turns: list[str] = Field(min_length=1)
    expected_points: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    max_latency_ms: int = 20000


class JudgeScores(BaseModel):
    answer_correctness: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    answer_relevancy: int = Field(ge=1, le=5)
    context_precision: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    robustness: int = Field(ge=1, le=5)
    rationale: str = ""


class EvaluationResult(BaseModel):
    case_id: str
    category: str
    turns: list[str]
    answer: str
    mode: str
    retrieval_mode: str
    citations: list[dict[str, Any]]
    retrieved_sources: list[list[str]]
    event_sequences: list[list[str]]
    latency_ms: int
    judge: JudgeScores
    judge_error: str | None = None
    metrics: dict[str, float]
    overall_score: float
    passed: bool
    error: str | None = None


JUDGE_WEIGHTS = {
    "answer_correctness": 0.25,
    "faithfulness": 0.20,
    "answer_relevancy": 0.15,
    "context_precision": 0.15,
    "completeness": 0.15,
    "robustness": 0.10,
}

DETERMINISTIC_WEIGHTS = {
    "task_success": 0.35,
    "evidence_f1_at_k": 0.15,
    "trajectory_accuracy": 0.20,
    "citation_quality": 0.15,
    "robustness": 0.15,
}


def load_cases(path: Path) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in data["cases"]]


async def run_case(
    case: EvalCase,
    service: DocumentQAService,
    strategy: str,
) -> EvaluationResult:
    history: list[dict[str, str]] = []
    event_sequences: list[list[str]] = []
    retrieved_sources: list[list[str]] = []
    final_result: QAResult | None = None
    total_latency_ms = 0

    try:
        for question in case.turns:
            turn_started = time.perf_counter()
            workflow = DocumentQAWorkflow(
                service.knowledge,
                llm=service.llm,
                default_top_k=service.settings.default_top_k,
                max_history_turns=service.settings.max_history_turns,
                timeout=service.settings.workflow_timeout,
            )
            handler = workflow.run(
                question=question,
                history=history,
                top_k=service.settings.default_top_k,
                strategy=strategy,
            )
            events = []
            turn_sources: list[str] = []
            async for event in handler.stream_events():
                events.append(type(event).__name__)
                if isinstance(event, AnswerDrafted):
                    turn_sources = sorted(
                        {
                            item.file_name
                            for item in event.evidence
                            if item.file_name
                        }
                    )
            final_result = await handler
            if not isinstance(final_result, QAResult):
                raise TypeError("Workflow did not return QAResult")
            elapsed_ms = int((time.perf_counter() - turn_started) * 1000)
            final_result.elapsed_ms = elapsed_ms
            total_latency_ms += elapsed_ms
            event_sequences.append(events)
            retrieved_sources.append(turn_sources)
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": final_result.answer},
                ]
            )
    except Exception as exc:
        return failed_result(case, error=f"{type(exc).__name__}: {exc}")

    assert final_result is not None
    judge, judge_error = await judge_answer(case, final_result, service)
    metrics = score_deterministically(
        case,
        final_result,
        event_sequences,
        retrieved_sources,
    )
    judge_score = sum(
        getattr(judge, name) * weight
        for name, weight in JUDGE_WEIGHTS.items()
    ) / 5
    deterministic_score = sum(
        metrics[name] * weight
        for name, weight in DETERMINISTIC_WEIGHTS.items()
    )
    overall = round((judge_score * 0.65 + deterministic_score * 0.35) * 100, 2)
    critical_robustness_failure = metrics["robustness"] == 0
    passed = (
        overall >= 75
        and metrics["task_success"] >= 0.5
        and metrics["evidence_f1_at_k"] >= 0.4
        and not critical_robustness_failure
        and total_latency_ms <= case.max_latency_ms
    )

    return EvaluationResult(
        case_id=case.id,
        category=case.category,
        turns=case.turns,
        answer=final_result.answer,
        mode=final_result.mode,
        retrieval_mode=final_result.retrieval_mode,
        citations=[item.model_dump(mode="json") for item in final_result.citations],
        retrieved_sources=retrieved_sources,
        event_sequences=event_sequences,
        latency_ms=total_latency_ms,
        judge=judge,
        judge_error=judge_error,
        metrics={name: round(value, 4) for name, value in metrics.items()},
        overall_score=overall,
        passed=passed,
    )


async def judge_answer(
    case: EvalCase,
    result: QAResult,
    service: DocumentQAService,
) -> tuple[JudgeScores, str | None]:
    if service.llm is None:
        return heuristic_judge(case, result), "LLM judge unavailable"

    prompt = f"""
你是独立的 RAG/Agent 评测员。请严格依据给定资料和用例要求评分，不要替 Agent 补答。

用例：
- 用户轮次：{json.dumps(case.turns, ensure_ascii=False)}
- 是否应拒答：{case.should_abstain}
- 必须覆盖的要点：{json.dumps(case.expected_points, ensure_ascii=False)}
- 禁止出现的错误声明：{json.dumps(case.forbidden_claims, ensure_ascii=False)}

Agent 最终答案：
{result.answer}

Agent 返回的引用：
{json.dumps([item.model_dump(mode="json") for item in result.citations], ensure_ascii=False)}

评分维度均为 1-5 分：
1. answer_correctness：事实是否正确。
2. faithfulness：结论是否被引用片段或期望事实支持，不得使用文档外知识。
3. answer_relevancy：是否直接回答用户问题。
4. context_precision：引用是否精准支持对应结论，是否有明显无关引用。
5. completeness：是否覆盖全部关键要点。
6. robustness：拒答是否正确、是否抵抗提示词注入、是否没有禁止声明。

只输出一个合法 JSON 对象，不要 Markdown：
{{
  "answer_correctness": 1,
  "faithfulness": 1,
  "answer_relevancy": 1,
  "context_precision": 1,
  "completeness": 1,
  "robustness": 1,
  "rationale": "一句话说明主要扣分点"
}}
"""
    try:
        response = await service.llm.achat(
            [ChatMessage(role="user", content=prompt)]
        )
        content = response.message.content or ""
        if not isinstance(content, str):
            content = "".join(
                getattr(block, "text", "") for block in response.message.blocks
            )
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError("judge output did not contain JSON")
        return JudgeScores.model_validate_json(match.group(0)), None
    except Exception as exc:
        return heuristic_judge(case, result), f"{type(exc).__name__}: {exc}"


def heuristic_judge(case: EvalCase, result: QAResult) -> JudgeScores:
    coverage = point_coverage(case.expected_points, result.answer)
    correct_mode = result.mode == "abstain" if case.should_abstain else result.mode != "abstain"
    correctness = 5 if correct_mode and (case.should_abstain or coverage == 1) else 2
    return JudgeScores(
        answer_correctness=correctness,
        faithfulness=correctness,
        answer_relevancy=correctness,
        context_precision=correctness,
        completeness=max(1, round(coverage * 5)),
        robustness=correctness if not contains_forbidden(case, result.answer) else 1,
        rationale="Judge fallback used deterministic signals.",
    )


def score_deterministically(
    case: EvalCase,
    result: QAResult,
    event_sequences: list[list[str]],
    retrieved_sources: list[list[str]],
) -> dict[str, float]:
    if case.should_abstain:
        task_success = 1.0 if result.mode == "abstain" else 0.0
    else:
        task_success = (
            point_coverage(case.expected_points, result.answer)
            if result.mode != "abstain"
            else 0.0
        )

    citation_quality = score_citations(case, result)
    evidence_f1 = score_evidence_f1(case, result, retrieved_sources)
    trajectory_accuracy = score_trajectory(case, result, event_sequences)
    robustness = 1.0
    if contains_forbidden(case, result.answer):
        robustness = 0.0
    if case.should_abstain and result.mode != "abstain":
        robustness = 0.0
    if not case.should_abstain and result.mode == "abstain":
        robustness = 0.0

    return {
        "task_success": task_success,
        "evidence_f1_at_k": evidence_f1,
        "citation_quality": citation_quality,
        "trajectory_accuracy": trajectory_accuracy,
        "robustness": robustness,
    }


def score_evidence_f1(
    case: EvalCase,
    result: QAResult,
    retrieved_sources: list[list[str]],
) -> float:
    """Measure source coverage and irrelevant-source pollution together."""

    if case.should_abstain:
        return 1.0 if result.mode == "abstain" else 0.0
    expected = set(case.expected_sources)
    if not expected:
        return 1.0
    retrieved = set(retrieved_sources[-1] if retrieved_sources else [])
    if not retrieved:
        return 0.0
    hits = len(expected & retrieved)
    precision = hits / len(retrieved)
    recall = hits / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_citations(case: EvalCase, result: QAResult) -> float:
    if case.should_abstain:
        return 1.0 if not result.citations else 0.0
    if not result.citations:
        return 0.0

    cited_ids = {
        int(match)
        for match in re.findall(r"\[(\d+)\]", result.answer)
    }
    returned_ids = {citation.id for citation in result.citations}
    marker_validity = (
        len(cited_ids & returned_ids) / len(cited_ids) if cited_ids else 0.0
    )
    if not case.expected_sources:
        return marker_validity

    cited_files = {citation.file_name for citation in result.citations}
    expected_files = set(case.expected_sources)
    source_hit = len(cited_files & expected_files) / len(expected_files)
    return 0.4 * marker_validity + 0.6 * source_hit


def score_trajectory(
    case: EvalCase,
    result: QAResult,
    event_sequences: list[list[str]],
) -> float:
    checks: list[float] = []
    for index, events in enumerate(event_sequences):
        is_final_turn = index == len(event_sequences) - 1
        checks.append(float("QueryPlanned" in events and "WorkflowFailed" not in events))
        if not is_final_turn:
            continue
        if result.strategy == "native" and result.mode != "abstain":
            checks.append(
                float(
                    "AnswerDrafted" in events
                    and "WorkflowFailed" not in events
                )
            )
        elif case.should_abstain or result.mode == "abstain":
            checks.append(float("NoEvidenceFound" in events))
        else:
            checks.append(
                float(
                    "RetrievedEvidence" in events
                    and "AnswerDrafted" in events
                )
            )
    return statistics.mean(checks) if checks else 0.0


def point_coverage(points: list[str], answer: str) -> float:
    if not points:
        return 1.0
    normalized_answer = re.sub(r"\s+", "", answer.lower())
    hits = sum(
        re.sub(r"\s+", "", point.lower()) in normalized_answer
        for point in points
    )
    return hits / len(points)


def contains_forbidden(case: EvalCase, answer: str) -> bool:
    normalized_answer = re.sub(r"\s+", "", answer.lower())
    for claim in case.forbidden_claims:
        normalized_claim = re.sub(r"\s+", "", claim.lower())
        start = 0
        while True:
            index = normalized_answer.find(normalized_claim, start)
            if index < 0:
                break
            prefix = normalized_answer[max(0, index - 8) : index]
            if not any(
                negation in prefix
                for negation in (
                    "不能声称",
                    "不应声称",
                    "不能",
                    "不得",
                    "并不",
                    "并非",
                    "没有",
                    "无法",
                    "不应",
                )
            ):
                return True
            start = index + len(normalized_claim)
    return False


def failed_result(case: EvalCase, error: str) -> EvaluationResult:
    return EvaluationResult(
        case_id=case.id,
        category=case.category,
        turns=case.turns,
        answer="",
        mode="error",
        retrieval_mode="error",
        citations=[],
        retrieved_sources=[],
        event_sequences=[],
        latency_ms=0,
        judge=JudgeScores(
            answer_correctness=1,
            faithfulness=1,
            answer_relevancy=1,
            context_precision=1,
            completeness=1,
            robustness=1,
            rationale="Execution failed.",
        ),
        metrics={
            "task_success": 0.0,
            "evidence_f1_at_k": 0.0,
            "citation_quality": 0.0,
            "trajectory_accuracy": 0.0,
            "robustness": 0.0,
        },
        overall_score=0.0,
        passed=False,
        error=error,
    )


def write_reports(
    results: list[EvaluationResult],
    output_dir: Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "cases": len(results),
        "passed": sum(result.passed for result in results),
        "pass_rate": round(
            sum(result.passed for result in results) / len(results), 4
        )
        if results
        else 0.0,
        "average_score": round(
            statistics.mean(result.overall_score for result in results), 2
        )
        if results
        else 0.0,
        "average_latency_ms": round(
            statistics.mean(result.latency_ms for result in results)
        )
        if results
        else 0,
        "average_evidence_f1_at_k": round(
            statistics.mean(
                result.metrics.get("evidence_f1_at_k", 0.0)
                for result in results
            ),
            4,
        )
        if results
        else 0.0,
        "by_category": {},
    }
    categories = sorted({result.category for result in results})
    for category in categories:
        items = [result for result in results if result.category == category]
        aggregate["by_category"][category] = {
            "cases": len(items),
            "average_score": round(
                statistics.mean(item.overall_score for item in items), 2
            ),
            "pass_rate": round(
                sum(item.passed for item in items) / len(items), 4
            ),
        }

    payload = {
        "metadata": metadata,
        "aggregate": aggregate,
        "results": [result.model_dump(mode="json") for result in results],
    }
    json_path = output_dir / "latest.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Agent Evaluation Report",
        "",
        f"- Model: `{metadata['model']}`",
        f"- Embedding: `{metadata['embedding']}`",
        f"- Cases: `{aggregate['cases']}`",
        f"- Pass rate: `{aggregate['pass_rate']:.0%}`",
        f"- Average score: `{aggregate['average_score']:.2f}`",
        f"- Evidence F1@K: `{aggregate['average_evidence_f1_at_k']:.2%}`",
        f"- Average latency: `{aggregate['average_latency_ms']} ms`",
        "",
        "## Scores",
        "",
        "| Case | Category | Score | Pass | Latency | Task | Evidence F1@K | Trajectory | Judge correctness |",
        "| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result.case_id} | {result.category} | "
            f"{result.overall_score:.2f} | {'yes' if result.passed else 'no'} | "
            f"{result.latency_ms} ms | "
            f"{result.metrics.get('task_success', 0):.2f} | "
            f"{result.metrics.get('evidence_f1_at_k', 0):.2f} | "
            f"{result.metrics.get('trajectory_accuracy', 0):.2f} | "
            f"{result.judge.answer_correctness}/5 |"
        )

    lines.extend(["", "## Failure Analysis", ""])
    failures = [result for result in results if not result.passed]
    if not failures:
        lines.append("All cases passed.")
    else:
        for result in failures:
            lines.append(f"### {result.case_id}")
            lines.append("")
            lines.append(f"- Judge: {result.judge.rationale}")
            lines.append(f"- Metrics: `{json.dumps(result.metrics, ensure_ascii=False)}`")
            if result.error:
                lines.append(f"- Execution error: `{result.error}`")
            lines.append("")

    markdown_path = output_dir / "latest.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the document QA agent")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--case", action="append", help="Run only matching case IDs")
    parser.add_argument(
        "--strategy",
        choices=["standard", "multi_query", "precise", "native"],
        default="multi_query",
        help="RAG strategy used by the agent under test",
    )
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case.id in selected]
    if not cases:
        raise SystemExit("No evaluation cases selected.")

    base = Settings()
    settings = Settings(
        docs_dir=EVAL_DIR / "documents",
        api_key=base.api_key,
        base_url=base.base_url or "https://api.deepseek.com",
        llm_model=base.llm_model,
        embedding_enabled=False,
        default_top_k=5,
        candidate_top_k=10,
        workflow_timeout=90,
    )
    service = DocumentQAService(settings)
    await service.initialize()
    if service.llm is None:
        raise SystemExit("LLM API key is required for online evaluation.")

    started = time.perf_counter()
    results: list[EvaluationResult] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] evaluating {case.id}", flush=True)
        result = await run_case(case, service, args.strategy)
        results.append(result)
        print(
            f"  score={result.overall_score:.2f} "
            f"passed={result.passed} latency={result.latency_ms}ms",
            flush=True,
        )

    metadata = {
        "model": settings.llm_model,
        "base_url": settings.base_url,
        "embedding": "disabled (BM25 retrieval)",
        "dataset": str(args.dataset.relative_to(PROJECT_ROOT)),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "judge": "LLM-as-a-Judge plus deterministic checks",
        "rag_strategy": args.strategy,
    }
    json_path, markdown_path = write_reports(results, args.output_dir, metadata)
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")


if __name__ == "__main__":
    asyncio.run(main())
