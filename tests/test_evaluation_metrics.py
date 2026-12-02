from evals.run_eval import (
    DETERMINISTIC_WEIGHTS,
    EvalCase,
    score_evidence_f1,
)
from docqa.models import QAResult


def make_case(
    *,
    expected_sources: list[str],
    should_abstain: bool = False,
) -> EvalCase:
    return EvalCase(
        id="metric-test",
        category="factual",
        turns=["测试问题"],
        expected_sources=expected_sources,
        should_abstain=should_abstain,
    )


def test_evidence_f1_balances_source_coverage_and_noise() -> None:
    case = make_case(
        expected_sources=["product.md", "security.md"],
    )
    result = QAResult(question="测试", answer="答案 [1]")

    assert (
        score_evidence_f1(
            case,
            result,
            [["product.md"]],
        )
        == 2 / 3
    )
    assert (
        score_evidence_f1(
            case,
            result,
            [["product.md", "security.md", "unrelated.md"]],
        )
        == 0.8
    )
    assert score_evidence_f1(case, result, [["unrelated.md"]]) == 0.0


def test_evidence_f1_rewards_correct_abstention() -> None:
    case = make_case(expected_sources=[], should_abstain=True)
    abstained = QAResult(question="测试", answer="证据不足", mode="abstain")
    answered = QAResult(question="测试", answer="编造答案", mode="llm-grounded")

    assert score_evidence_f1(case, abstained, [[]]) == 1.0
    assert score_evidence_f1(case, answered, [["product.md"]]) == 0.0


def test_deterministic_weights_include_evidence_f1() -> None:
    assert "evidence_f1_at_k" in DETERMINISTIC_WEIGHTS
    assert abs(sum(DETERMINISTIC_WEIGHTS.values()) - 1.0) < 1e-9
