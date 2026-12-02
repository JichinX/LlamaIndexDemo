# LlamaIndex 文档问答 Agent

面试复习与现场演示文档：

- [项目知识点导览](docs/PROJECT_GUIDE.md)
- [LlamaIndex 框架深度补充](docs/LLAMAINDEX_DEEP_DIVE.md)
- [面试模拟问答](docs/INTERVIEW_QA.md)

这是一个基于 LlamaIndex 的文档问答 Agent 示例。核心编排使用 LlamaIndex Workflows 的 typed event + `@step` 模型，覆盖查询规划、混合检索、证据回答、引用审校和无证据拒答。

## 核心流程

```text
StartEvent
  └─ plan_query ──────────────> QueryPlanned
                                  └─ retrieve_evidence
                                       ├─ NoEvidenceFound ─> handle_no_evidence ─> StopEvent
                                       └─ RetrievedEvidence
                                            └─ draft_answer ─> AnswerDrafted
                                                 └─ review_answer
                                                      ├─ 无引用时重试 ─> QueryPlanned
                                                      └─ 完成 ────────> StopEvent
```

每个事件都携带明确的数据结构。检索得到的节点以 `RetrievedChunk` 沿事件链向下传递，最终转换成用户可见的 `citations`，因此回答可以追溯到文件、页码和原文片段。

## LlamaIndex 能力

- `SimpleDirectoryReader` 支持 Markdown、TXT、PDF、DOCX、PPTX、XLSX、HTML、CSV 和 JSON。
- `IngestionPipeline` 与 `SentenceWindowNodeParser` 建立句子窗口，保留精确命中和相邻上下文。
- 配置 API Key 时使用 BM25 + OpenAI 向量检索，并通过 `QueryFusionRetriever` 融合结果。
- `MetadataReplacementPostProcessor` 在检索后补回句子窗口。
- 没有 API Key 时自动使用 BM25 和本地抽取式回答，不需要外部服务也能运行。
- `/chat/stream` 直接消费 `WorkflowHandler.stream_events()`，输出 SSE 事件流。

## RAG 策略

前端和 `/chat` 接口支持四种策略：

| 策略 | 检索方式 | 适用场景 |
| --- | --- | --- |
| `standard` | 单查询 BM25/向量检索 | 简单、低延迟问题 |
| `multi_query` | LLM 查询扩展 + 多路检索 + RRF 融合 | 多事实、比较和复杂问题 |
| `precise` | 多查询 + RRF + 相关度重排 + 自适应上下文压缩 | 长文档和需要更高精度的场景 |
| `native` | `RouterQueryEngine` + `CitationQueryEngine` + `SubQuestionQueryEngine` | 演示 LlamaIndex 原生 Query Engine 组合 |

返回结果包含实际使用的 `strategy`、`retrieval_queries` 和 `retrieval_mode`。前端输入框下方可以直接切换策略。

### LlamaIndex 原生模式

选择“原生 · Router / 子问题”后，Workflow 会进入 LlamaIndex 原生 Query Engine 分支：

1. `SummaryIndex` 提供全文总览 Query Engine。
2. `CitationQueryEngine` 提供具体事实和引用问答。
3. 两个引擎通过 `QueryEngineTool` 暴露给 `RouterQueryEngine`。
4. `LLMSingleSelector` 选择总览或具体引用引擎。
5. “分别、比较、区别、以及”等复杂问题自动交给 `SubQuestionQueryEngine`。
6. 子问题由自定义 `BaseQuestionGenerator` 生成，最终通过 `TreeSummarize` 汇总。

路由结果、选中的 Query Engine、子问题组件和来源节点都会写入 `diagnostics`，并在前端答案标签中显示。

### 增量摄取与持久化

`IngestionPipeline` 现在连接持久化 `SimpleDocumentStore` 和 `IngestionCache`：

- 索引元数据位于 `data/.docqa_index/docstore.json`。
- 摄取缓存位于 `data/.docqa_index/ingestion_cache.json`。
- 使用 `DUPLICATES_ONLY` 去重策略，避免重复节点。
- 前端“LlamaIndex 框架能力”面板显示 Pipeline 节点、Docstore 文档和 Cache 项数。

未配置 LLM 时，原生 Query Engine 会自动降级为本地精准 RAG，页面仍能工作。

## 启动

```bash
uv sync
uv run uvicorn main:app --reload
```

打开 `http://127.0.0.1:8000/docs` 查看接口。`data/docs` 内已有两篇示例文档。

前端入口为 `http://127.0.0.1:8000/`，支持：

- 三栏工作台：左侧历史会话、中间聊天、右侧工作区。
- 左右两栏独立收起和展开。
- 浏览器本地保存历史会话，刷新后可恢复内容。
- 上传文档、预览原文和查看回答产物。
- 输入区提供附件、RAG 策略和引用显隐按钮。
- 流式展示 Workflow 进度、答案和可展开引用。
- 多轮追问、回答反馈、无证据拒答和网络重试。
- 移动端工作区使用抽屉布局。

旧版单栏页面仍保留在 `http://127.0.0.1:8000/classic`。

如需启用 LLM 生成和向量检索：

```bash
cp .env.example .env
# 在 .env 中填写 OPENAI_API_KEY
uv run uvicorn main:app --reload
```

OpenAI 兼容服务可通过 `OPENAI_BASE_URL` 配置。

当前本地 `.env` 已配置：

```text
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-flash
OPENAI_EMBEDDING_ENABLED=false
```

应用使用 `OpenAILike` 适配非 OpenAI 官方模型名。DeepSeek 当前通过 BM25 检索，LLM 负责查询规划和基于证据的回答。API Key 优先从项目根目录 `deepseek_api_key` 读取，该文件已在 `.gitignore` 中排除。

## 调用示例

上传文档：

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -F "files=@./data/docs/llamaindex-guide.md"
```

普通问答：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"Workflows 使用什么编排模型？","session_id":"demo"}'
```

事件流：

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"检索不到证据时会发生什么？","session_id":"demo"}'
```

事件流包含 `ProgressEvent`、`QueryPlanned`、`RetrievedEvidence`、`AnswerDrafted` 和 `completed`，可以直接观察 Workflow 的分支和重试过程。

## 主要目录

```text
docqa/knowledge.py  # LlamaIndex 读取、切分、索引和混合检索
docqa/llama_features.py # Router/SubQuestion/Citation 原生 Query Engine
docqa/events.py     # Workflow typed events
docqa/workflow.py   # @step 编排与答案审校
docqa/service.py    # 会话、Workflow 生命周期和 SSE
main.py             # FastAPI 接口
tests/              # 本地 BM25、分支、事件流和 API 测试
```

运行测试：

```bash
uv run pytest -q
```

## Agent 评测

项目包含独立的评测语料、golden dataset 和评分脚本：

```bash
uv run python evals/run_eval.py

# 指定待测 RAG 策略
uv run python evals/run_eval.py --strategy precise
uv run python evals/run_eval.py --strategy native
```

评测采用 RAGAS 风格质量指标、Agent 任务/轨迹指标和 LLM-as-a-Judge 双轨评分，覆盖事实问答、多事实问答、策略推理、正确拒答、提示词注入、多轮追问和上下文比较。

其中 `evidence_f1_at_k` 是一个独立于最终答案的检索指标：同时检查期望来源是否进入最终证据集合，以及证据集合中混入了多少无关来源。它用于区分“检索到了正确资料”和“模型碰巧答对”，权重占确定性评分的 15%。

最新结果见 [评测报告](evals/results/latest.md)，评分方法见 [评测说明](evals/README.md)。
LlamaIndex 原生模式评测见 [原生模式报告](evals/results/native/latest.md)。

## 用户视角评测

使用 Playwright 执行真实浏览器用户旅程：

```bash
uv run python evals/user_ux_eval.py
```

评测覆盖提问、引用核验、越界拒答、上传后问答、反馈、新对话、断网重试、键盘操作和移动端适配。报告写入 [用户视角评测](evals/results/ux/latest.md)，同时保存桌面端与移动端截图。

## 面试演示路线

建议按“问题 → 设计 → 取舍 → 证据”讲解，而不是逐个展示功能：

1. 先说明目标是可追溯的文档问答，而不是通用聊天。
2. 展示 `IngestionPipeline + SentenceWindowNodeParser` 如何构建知识层。
3. 对比标准、多查询、精准和 LlamaIndex 原生模式的设计边界。
4. 展示一次带引用回答，再展示证据不足时的拒答。
5. 使用 `native` 模式说明 `RouterQueryEngine` 和 `SubQuestionQueryEngine`。
6. 打开“LlamaIndex 框架能力”面板，说明 Docstore、Cache、Query Engine 和 Workflow 的组合。
7. 用 `Evidence Source F1@K` 说明检索证据质量，再用答案正确性和引用准确性说明生成质量。
8. 主动说明同模型 Judge、真实业务语料和向量检索验证仍有限。
