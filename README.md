# LlamaIndex 文档问答 Agent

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

## 启动

```bash
uv sync
uv run uvicorn main:app --reload
```

打开 `http://127.0.0.1:8000/docs` 查看接口。`data/docs` 内已有两篇示例文档。

前端入口为 `http://127.0.0.1:8000/`，支持：

- 上传文档并查看当前索引状态。
- 流式展示 Workflow 进度、答案和可展开引用。
- 多轮追问、新建对话和回答反馈。
- 无证据拒答、网络错误提示和失败重试。
- 桌面与移动端响应式布局。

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
```

评测采用 RAGAS 风格质量指标、Agent 任务/轨迹指标和 LLM-as-a-Judge 双轨评分，覆盖事实问答、多事实问答、策略推理、正确拒答、提示词注入、多轮追问和上下文比较。

最新结果见 [评测报告](evals/results/latest.md)，评分方法见 [评测说明](evals/README.md)。

## 用户视角评测

使用 Playwright 执行真实浏览器用户旅程：

```bash
uv run python evals/user_ux_eval.py
```

评测覆盖提问、引用核验、越界拒答、上传后问答、反馈、新对话、断网重试、键盘操作和移动端适配。报告写入 [用户视角评测](evals/results/ux/latest.md)，同时保存桌面端与移动端截图。
