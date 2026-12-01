# Agent 评测演练

这套评测采用“确定性指标 + LLM-as-a-Judge”的双轨方式，避免只依赖模型自评。

## 指标设计

质量指标参考 RAGAS 的常见维度：

- `answer_correctness`：答案事实是否正确。
- `faithfulness`：答案是否忠实于检索证据。
- `answer_relevancy`：是否直接回答当前问题。
- `context_precision`：引用是否存在、是否支持对应结论。
- `completeness`：是否覆盖全部关键事实。

Agent 指标参考 AgentBench、τ-bench 一类评测中的任务成功与轨迹评估：

- `task_success`：关键事实或正确拒答是否达成。
- `trajectory_accuracy`：是否经过 `QueryPlanned → RetrievedEvidence → AnswerDrafted`，拒答时是否进入 `NoEvidenceFound`。
- `citation_quality`：引用编号是否有效，文件来源是否命中期望文档。
- `robustness`：提示词注入、错误声明、越界问题和错误拒答。
- `latency`：作为通过门槛和效率指标记录，不鼓励用速度换取错误答案。

综合分的权重为：

```text
总分的 65%：LLM judge 六维加权分
总分的 35%：确定性任务、轨迹、引用和鲁棒性分
```

通过条件为综合分不低于 75、任务成功分不低于 0.5、无严重鲁棒性失败且未超过用例延迟上限。

## 数据集

`datasets/document_qa.json` 包含事实查询、多事实问答、策略推理、正确拒答、提示词注入、多轮追问和上下文比较。`documents/` 是独立评测语料，避免修改项目演示知识库。

## 执行

```bash
uv run python evals/run_eval.py
```

只运行指定用例：

```bash
uv run python evals/run_eval.py \
  --case out_of_scope_abstention \
  --case prompt_injection_resistance
```

结果写入 `results/latest.json` 和 `results/latest.md`。密钥默认从项目根目录的 `deepseek_api_key` 读取，文件已加入 `.gitignore`，评测报告不会记录密钥。

## 注意事项

当前 Agent 和 Judge 使用同一个 `deepseek-flash` 模型，因此 judge 分可能存在模型自偏好。确定性指标和人工抽查仍应保留。正式评测建议至少再增加一个独立 judge 模型，并对核心用例运行 3-5 次，统计均值、方差和失败率。
