# LlamaIndex 文档问答 Agent：项目知识点导览

本文档用于面试前复习、现场讲解和代码导航。目标不是罗列功能，而是说明项目为什么这样设计、每个 LlamaIndex 组件解决了什么问题，以及哪些结论有真实证据。

## 1. 30 秒项目介绍

这是一个以“答案可追溯”为目标的文档问答 Agent。

项目使用 LlamaIndex 完成文档摄取、句子窗口切分、BM25/向量检索、多查询融合、Query Engine 路由和带引用回答，再用 Workflows 将查询规划、证据检索、答案生成和引用审校组织成 typed event + `@step` 流程。

前端支持文档上传、流式进度、引用展开、策略切换、错误重试和移动端。评测同时检查答案质量、Workflow 轨迹、引用质量和检索证据质量。

## 2. 项目要解决的问题

普通“上传文档 + 向量检索 + 生成一句话”的 Demo 有三个常见问题：

1. 模型可能使用文档之外的知识。
2. 回答正确但无法说明来源。
3. 最终答案看似正确，检索上下文却混入大量无关内容。

本项目围绕这三个问题设计：

- 使用证据约束回答。
- 返回文件、页码和原文片段。
- 证据不足时拒答。
- 把检索质量和生成质量分开评价。

## 3. 总体架构

```text
文档上传
  ↓
SimpleDirectoryReader
  ↓
IngestionPipeline
  ├─ SentenceWindowNodeParser
  ├─ SimpleDocumentStore
  └─ IngestionCache
  ↓
BM25Retriever / VectorStoreIndex
  ↓
standard / multi_query / precise / native
  ↓
Workflow typed events
  ├─ QueryPlanned
  ├─ RetrievedEvidence / native AnswerDrafted
  ├─ AnswerDrafted
  └─ StopEvent / NoEvidenceFound
  ↓
FastAPI + SSE
  ↓
Web 前端
```

## 4. 代码地图

| 文件 | 职责 | 面试重点 |
| --- | --- | --- |
| [knowledge.py](../docqa/knowledge.py) | 摄取、索引、检索、RRF、上下文压缩 | LlamaIndex 数据层 |
| [llama_features.py](../docqa/llama_features.py) | Router、Citation、SubQuestion Query Engine | LlamaIndex 原生抽象 |
| [events.py](../docqa/events.py) | Workflow typed events | 事件驱动编排 |
| [workflow.py](../docqa/workflow.py) | `@step` 状态机、回答和引用审校 | Agent 主流程 |
| [service.py](../docqa/service.py) | 会话、Workflow 生命周期、SSE | 应用服务层 |
| [models.py](../docqa/models.py) | Pydantic 请求、响应和策略枚举 | 数据契约 |
| [main.py](../main.py) | FastAPI、上传、问答、静态前端 | API 层 |
| [web/app.js](../web/app.js) | SSE 消费、引用交互、反馈和重试 | 用户交互 |
| [run_eval.py](../evals/run_eval.py) | RAG/Agent 评测 | 质量证据 |

推荐阅读顺序：

```text
models.py
→ knowledge.py
→ llama_features.py
→ events.py
→ workflow.py
→ service.py
→ main.py
→ run_eval.py
```

## 5. 文档摄取：LlamaIndex 的数据层

### 5.1 SimpleDirectoryReader

负责把目录中的 Markdown、TXT、PDF、DOCX、PPTX、XLSX、HTML、CSV 和 JSON 转成 `Document`。

每个文档保留：

- `file_name`
- `source_path`
- 解析器提供的页码等元数据

### 5.2 IngestionPipeline

摄取流水线当前包含：

- `SentenceWindowNodeParser`
- 持久化 `SimpleDocumentStore`
- 持久化 `IngestionCache`
- `DUPLICATES_ONLY` 去重策略

持久化文件：

```text
data/.docqa_index/docstore.json
data/.docqa_index/ingestion_cache.json
```

面试表达：

> 这里不只是把文档切块。我用 IngestionPipeline 管理转换、去重和缓存，并把 Docstore 和 Cache 持久化。当前运行时检索结构仍会重建，因此更接近可演示的增量摄取，而不是完整生产级索引。

### 5.3 SentenceWindowNodeParser

普通固定长度切分会遇到两个问题：

- 切得太短，命中准确但缺少上下文。
- 切得太长，上下文完整但检索噪声大。

句子窗口策略先按句子建立节点，再在 metadata 中保存前后若干句。命中句子后，通过 `MetadataReplacementPostProcessor` 把相邻上下文补回来。

关键 metadata：

- `window`
- `original_text`

## 6. 检索策略

### 6.1 standard

单查询 BM25/向量检索。

适用：

- 简单事实问题。
- 对延迟敏感。

当前 DeepSeek 配置关闭 embedding，因此实际主要走 BM25。

### 6.2 multi_query

流程：

```text
用户问题
→ LLM 生成 2-4 个查询
→ 每个查询独立检索
→ RRF 融合
→ 返回证据
```

RRF 不直接混合 BM25 和向量检索的原始分数量纲，而是使用排名倒数融合，避免不同 Retriever 的分数不可比。

适用：

- 多事实问题。
- 需要从不同措辞召回资料。
- 比较和复合问题。

### 6.3 precise

在 multi-query 基础上增加：

- 内容词覆盖重排。
- 长上下文自适应压缩。
- 只保留相关句子及相邻上下文。

当前只在窗口长度超过 700 字符时压缩，避免短窗口不必要的上下文损失。

### 6.4 native

使用 LlamaIndex 原生 Query Engine 组合：

```text
SummaryIndex
+ CitationQueryEngine
→ QueryEngineTool
→ RouterQueryEngine
```

复杂问题进入：

```text
SubQuestionQueryEngine
→ 自定义 BaseQuestionGenerator
→ CitationQueryEngine / SummaryIndex
→ TreeSummarize
```

选择规则：

- 普通问题由 `LLMSingleSelector` 在总览和具体引用引擎之间选择。
- 包含“分别、比较、区别、以及”等问题进入子问题分解。

## 7. Workflow 编排

核心步骤：

| Step | 输入事件 | 输出事件 | 作用 |
| --- | --- | --- | --- |
| `plan_query` | `StartEvent` | `QueryPlanned` | 改写问题并生成查询 |
| `retrieve_evidence` | `QueryPlanned` | `RetrievedEvidence` / `NoEvidenceFound` / `AnswerDrafted` | 普通或多查询检索；native 分支直接执行 Query Engine |
| `draft_answer` | `RetrievedEvidence` | `AnswerDrafted` | 基于证据生成答案 |
| `review_answer` | `AnswerDrafted` | `QueryPlanned` / `StopEvent` | 检查引用，必要时重试 |
| `handle_no_evidence` | `NoEvidenceFound` | `StopEvent` | 明确拒答 |

为什么使用 Workflow：

- 每一步的输入和输出显式类型化。
- 分支和重试不是藏在 Prompt 中。
- 中间事件可以流式展示。
- 评测可以检查实际执行轨迹。

## 8. 引用和可信回答

### 8.1 回答约束

Prompt 要求：

- 只使用提供资料。
- 关键结论附带 `[n]`。
- 资料不足时拒答。
- 不编造引用编号。

### 8.2 引用裁剪

模型可能给一句话附上多个来源。`_prune_citations` 比较结论和来源片段的词项重叠，只保留最直接的支持来源。

### 8.3 支持片段

`Citation.snippet` 不只展示最初命中的短句，还会从句子窗口中选取与最终答案最相关的支持句。

### 8.4 无证据拒答

`NoEvidenceFound` 是显式事件，而不是普通文本：

```text
NoEvidenceFound
→ handle_no_evidence
→ StopEvent(mode="abstain")
```

## 9. 多轮会话

服务层按 `session_id` 保存最近几轮问答。

查询规划会：

- 读取历史。
- 把“它、这个、上述方案”等问题改写成独立查询。
- 在缺少 LLM 时使用本地规则降级。

当前会话保存在进程内存中，服务重启后会丢失。

## 10. 前端和 API

主要接口：

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 文档、节点、模型和框架能力状态 |
| `POST /documents` | 上传并重建索引 |
| `GET /documents/preview/{file_name}` | 使用 LlamaIndex Reader 预览文档文本 |
| `POST /chat` | 普通问答 |
| `POST /chat/stream` | SSE 流式问答 |

前端能力：

- 三栏工作台：历史会话、聊天、工作区。
- 左右栏独立收起。
- 历史会话和回答产物保存在浏览器本地。
- 文件读取预览、上传与索引重建。
- 输入区附件、RAG 策略和引用显隐按钮。
- Workflow 进度、引用展开和回答反馈。
- 网络错误重试。
- 移动端工作区抽屉。

工作区产物来自最终回答和引用数据，不重新调用模型。文件预览通过 LlamaIndex Reader 解析文档文本。

## 11. 评测系统

### 11.1 双轨评分

```text
最终分 = LLM Judge 65% + 确定性指标 35%
```

LLM Judge：

- 答案正确性 25%
- 忠实度 20%
- 相关性 15%
- 引用精度 15%
- 完整性 15%
- 鲁棒性 10%

确定性指标：

- 任务成功 35%
- Evidence Source F1@K 15%
- Workflow 轨迹 20%
- 引用质量 15%
- 鲁棒性 15%

### 11.2 Evidence Source F1@K

它不是最终答案指标，而是检索指标：

```text
Precision = 命中期望来源 / 最终证据来源
Recall = 命中期望来源 / 期望来源总数
F1 = 2 × Precision × Recall / (Precision + Recall)
```

它同时惩罚：

- 没找到正确文档。
- 找到正确文档但混入大量无关文档。

当前 K 为 5，衡量文档级来源，不是节点级 Recall。

### 11.3 最新结果

多查询 RAG：

- 7/7 通过
- 综合分 98.10
- Evidence F1@K 69.05%
- 平均延迟约 5.5 秒

LlamaIndex 原生模式专项：

- 2/2 通过
- 综合分 92.50
- Evidence F1@K 50%

用户旅程：

- 7/7 通过
- 综合分 98.55

测试：

```text
17 passed
```

这些结果主要证明链路和设计有效，不代表真实业务准确率达到 99%。

## 12. 已知局限

- 评测集小且为合成数据。
- Agent 和 Judge 使用同一个 DeepSeek 模型。
- 当前 embedding 关闭，混合向量检索未作为主路径验证。
- PDF、DOCX、PPTX 和复杂表格缺少系统测试。
- BM25 检索结构启动时仍会重建。
- 文档删除、版本替换和增量删除语义不完整。
- 会话、反馈仍在内存或浏览器本地。
- 缺少鉴权、文档权限、限流、审计和生产监控。
- 原生 Query Engine 会多次调用模型，延迟和成本更高。

## 13. 建议的 8 分钟演示

1. **1 分钟：问题**

   文档问答不能只看答案，还要能追溯证据。

2. **1 分钟：架构**

   摄取 → 多策略检索 → Workflow → 引用 → 前端。

3. **2 分钟：普通问答**

   提问、流式进度、答案、引用展开。

4. **2 分钟：原生 Query Engine**

   总览问题走 Router，复杂问题走 SubQuestion。

5. **1 分钟：拒答和错误恢复**

   展示无证据拒答或断网重试。

6. **1 分钟：评测与取舍**

   说明高答案分与较低 Evidence F1 的差异，以及下一步优化。

## 14. 启动与验证

```bash
uv sync
uv run uvicorn main:app --reload
```

打开：

```text
http://127.0.0.1:8000/
```

测试：

```bash
uv run pytest -q
```

评测：

```bash
uv run python evals/run_eval.py --strategy multi_query
uv run python evals/run_eval.py --strategy native
uv run python evals/user_ux_eval.py
```

## 15. 必须记住的五句话

1. LlamaIndex 解决 RAG 基础设施，不自动保证业务效果。
2. 本项目不仅检索文档，还追踪证据节点和引用来源。
3. Workflow 用 typed event 明确表达分支、失败和重试。
4. native 模式展示 Router、Citation 和 SubQuestion Query Engine。
5. 当前是高质量面试 Demo，不是生产级 RAG 平台。
