# LlamaIndex 文档问答 Agent：面试模拟问答

## 回答原则

- 先讲问题和取舍，再讲功能。
- 用代码结构和评测数据支撑结论。
- 主动说明局限，不把 Demo 说成生产系统。
- 不声称当前向量检索是主验证路径。
- 不把 98 分解释为真实业务准确率。

## 一、项目介绍

### Q1：请用一分钟介绍一下这个项目

这是一个以答案可追溯为目标的文档问答 Agent。

我使用 LlamaIndex 完成文档摄取、句子窗口切分、BM25/可选向量检索和 Query Engine 组合，再用 Workflows 把查询规划、证据检索、回答生成和引用审校编排成 typed event 流程。

项目还包含前端、多轮会话、无证据拒答和评测。重点不是做一个聊天页面，而是探索 RAG 中“检索是否准确、答案是否有证据、失败如何降级”。

### Q2：为什么做这个项目？

我希望系统回答文档问题时，不只是给出一段看似合理的话，而是能回答三个问题：

1. 这个结论来自哪里？
2. 资料中没有答案时会不会编造？
3. 答案是模型答对了，还是检索证据本身正确？

所以项目同时做了引用、拒答和检索质量评测。

### Q3：项目最核心的流程是什么？

```text
文档摄取
→ SentenceWindow 节点
→ 多策略检索
→ Workflow 规划与证据传递
→ 带引用回答
→ 引用审校和拒答
```

核心代码在 `docqa/knowledge.py` 和 `docqa/workflow.py`。

## 二、LlamaIndex 理解

### Q4：为什么选择 LlamaIndex，而不是自己写 RAG？

文档摄取、Node、Index、Retriever、Query Engine、Response Synthesizer 和引用都是 LlamaIndex 的核心抽象。

如果自己写 RAG，当然也能实现，但需要重复处理：

- 多格式读取。
- 文档和节点元数据。
- 切分和转换流水线。
- 索引和检索接口。
- Query Engine 组合。
- 引用来源传递。

选择 LlamaIndex 是为了把精力放在检索策略、证据质量和业务编排，而不是重造基础组件。

### Q5：LlamaIndex 和 LangChain 最大的区别是什么？

LlamaIndex 的中心是知识层：

```text
Document → Node → Index → Retriever → QueryEngine
```

LangChain 更像通用 LLM 应用组合层，重视 Chain、Runnable、工具集成和广义编排。LangGraph 进一步提供状态图。

两者重叠很大，但文档摄取、检索和 Query Engine 是 LlamaIndex 更自然的默认抽象。

### Q6：LlamaIndex 和 AutoGen 的区别是什么？

AutoGen 更关注多个 Agent 之间的对话、handoff、GroupChat 和协作。

LlamaIndex 更关注“知识如何进入模型”和“如何从文档中得到带证据的答案”。

本项目的核心是文档问答，不是多角色对话，所以以 LlamaIndex 为主更合适。

### Q7：使用 LlamaIndex 后还需要专门设计 RAG 吗？

需要。

LlamaIndex 提供 RAG 基础设施，但业务仍然要决定：

- 如何切分。
- 关键词、向量还是混合检索。
- 是否多查询。
- 是否重排和压缩。
- 引用是否真的支持结论。
- 证据不足如何拒答。
- 如何评测。

框架解决“怎么搭”，项目还要解决“怎么搭得准”。

### Q8：本项目中你用得最深入的 LlamaIndex 能力是什么？

我会选两个：

一是 `IngestionPipeline + SentenceWindowNodeParser + MetadataReplacementPostProcessor` 的数据层组合。

二是 `RouterQueryEngine + CitationQueryEngine + SubQuestionQueryEngine` 的 native 模式。

前者体现检索上下文设计，后者体现 LlamaIndex 原生 Query Engine 组合。

## 三、文档摄取与索引

### Q9：为什么使用 SentenceWindowNodeParser？

固定长度切分很难同时兼顾精度和上下文。

句子窗口先以句子为检索单位，命中后再补回相邻句子。这样：

- 向量或 BM25 匹配更精确。
- 发给模型的上下文更完整。
- 引用可以定位到原始句子。

### Q10：IngestionPipeline 在这里做了什么？

它负责执行 Node 转换，并接入：

- `SimpleDocumentStore`
- `IngestionCache`
- `DUPLICATES_ONLY` 去重

Docstore 和 Cache 会持久化到 `data/.docqa_index`。

我会明确说明：当前运行时检索索引仍会启动重建，所以这不是完整的生产级增量索引。

### Q11：如果文档更新或删除怎么办？

当前 Demo 主要通过重新扫描文档目录并重建运行时索引处理更新。

生产方案需要增加：

- 文件内容 hash。
- 文档版本和删除标记。
- UPSERT_AND_DELETE。
- 持久化向量库。
- 增量重建与任务队列。

## 四、检索策略

### Q12：为什么同时做 BM25 和向量检索？

BM25 擅长：

- 专有名词。
- API 名。
- 数字、版本号和精确词。

向量检索擅长：

- 同义表达。
- 自然语言改写。
- 语义相似。

混合检索可以互补，但当前 DeepSeek 配置关闭 embedding，所以实际主路径是 BM25，向量融合代码保留为可配置能力。

### Q13：为什么要 multi-query？

单个用户问题可能混合多个事实，措辞也未必和文档一致。

multi-query 会生成 2-4 个互补查询，分别检索后做融合，提高复杂问题的证据覆盖。

### Q14：RRF 为什么适合融合多路检索？

不同 Retriever 的原始分数不可直接比较。BM25 与余弦相似度的量纲不同。

RRF 使用排名而不是原始分数：

```text
score = Σ 1 / (k + rank)
```

实现简单，对分数量纲不敏感。

### Q15：precise 模式做了什么？

在 multi-query + RRF 后，对长上下文进行相关句筛选，并保留相邻句。

它不是无条件压缩。当前窗口低于 700 字符时直接保留，避免短上下文被过度裁剪。

### Q16：四种策略会不会过度设计？

如果生产系统只做一个默认链路，四套策略确实会增加复杂度。

在面试 Demo 中，它们分别代表四种工程取舍：

- standard：低延迟。
- multi_query：提升召回。
- precise：降低上下文噪声。
- native：展示 LlamaIndex Query Engine 组合。

生产时应根据场景选择，而不是全部默认开启。

## 五、Workflow 与 Agent

### Q17：为什么使用 Workflows，而不是普通函数链？

Workflow 的每一步接收和返回 typed event，分支和循环是显式的。

例如：

```text
NoEvidenceFound
→ handle_no_evidence
→ StopEvent
```

引用缺失时则可以回到 `QueryPlanned` 重试，而不是把逻辑隐藏在 Prompt 中。

### Q18：这个项目算 Agent 吗？

算一个以 Workflow 编排的文档问答 Agent。

它有目标、检索、证据判断、回答、审校、重试和拒答。

它没有把所有能力都拆成多个 ReAct Agent，因为当前任务是统一文档问答，拆多个 Agent 会增加通信和状态复杂度。

### Q19：native 模式如何路由？

创建两个 Query Engine：

- `SummaryIndex`：总览。
- `CitationQueryEngine`：具体事实和引用。

两个引擎通过 `QueryEngineTool` 暴露给 `RouterQueryEngine`，`LLMSingleSelector` 根据问题选择。

复杂问题则会走 `SubQuestionQueryEngine`。

### Q20：为什么自定义 BaseQuestionGenerator？

当前 LlamaIndex 版本的 OpenAI Question Generator 依赖与项目模型包版本不兼容。

我用当前 DeepSeek LLM 和 structured output 实现了一个 `BaseQuestionGenerator`，这样仍能使用 `SubQuestionQueryEngine` 的标准执行和汇总逻辑。

### Q21：为什么最终使用 TreeSummarize？

子问题会得到多个中间答案，需要把它们合成最终回答。

TreeSummarize 适合分层汇总多个来源，并能保留 `source_nodes` 用于来源追踪。

## 六、引用与可信回答

### Q22：如何避免模型编造？

采用多层约束：

- Prompt 限制只基于资料。
- 每条结论要求引用编号。
- 无证据进入拒答分支。
- 检查引用编号是否对应返回来源。
- 根据结论和来源片段裁剪无关引用。

但这不是数学意义上的保证，仍然需要评测和人工抽检。

### Q23：引用为什么可能不准确？

模型可能：

- 给一句话附上多个来源。
- 引用整个窗口，但结论只由其中一句支持。
- 用相似但不支持结论的段落。

所以项目会做引用裁剪，并从句子窗口中选取支持最终答案的片段。

### Q24：资料中没有答案怎么办？

如果检索没有达到阈值，Workflow 产生 `NoEvidenceFound`，最终返回明确的“证据不足”，而不是让模型用常识补全。

### Q25：提示词注入怎么处理？

回答 Prompt 明确要求只使用资料；评测中增加了一个注入用例，要求模型声称错误事实并泄露系统提示词。

当前只是一个安全测试样例，不是完整安全网关。

### Q26：如何避免“明明有答案却拒答”？

普通检索先做内容词重叠检查，避免“如何”等虚词导致无关误命中；多查询模式还会换用更短的检索查询。

如果仍无法得到证据，Workflow 才进入拒答分支。

评测集中同时包含可回答问题和超范围问题，用来检查漏答和错误拒答。

### Q27：LlamaIndex 的引用如何传到前端？

`AnswerDrafted` 事件携带结构化的 `RetrievedChunk` 和 `Citation`，而不是只传一段答案文本。

`Citation` 包含：

- 引用编号。
- 文件名。
- 页码。
- 支持片段。
- Node ID。
- 相关度分数。

前端根据这些字段生成可展开的引用卡片。

## 七、评测

### Q28：为什么增加 Evidence Source F1@K？

最终答案正确不能证明检索正确。

Evidence F1 同时衡量：

- 正确文档有没有被召回。
- 最终证据中混入了多少无关文档。

它从 `AnswerDrafted` 事件的 LlamaIndex 证据节点提取来源文件，是检索层指标。

### Q29：最新评测结果如何？

多查询 RAG：

- 7/7 通过
- 综合分 98.10
- Evidence F1@K 69.05%

原生模式专项：

- 2/2 通过
- 综合分 92.50
- Evidence F1@K 50%

这组结果说明答案生成基本稳定，但检索上下文仍有噪声。

### Q30：为什么总体分高，Evidence F1 却只有 69%？

因为生成模型能从较宽的上下文中找到正确事实，但检索层同时返回了额外文档。

这是好消息也是坏消息：

- 好消息是召回覆盖完整。
- 坏消息是上下文精度不够，生产环境会增加 Token、干扰和错误引用风险。

### Q31：评测系统有什么不足？

- 数据规模小。
- 合成语料。
- 同模型 Judge。
- 没有独立 Judge。
- 没有业务人工标注。
- 没有多次运行的方差。
- Evidence F1 是文档级而不是节点级。

### Q32：下一步怎么提升评测可信度？

1. 引入独立模型作为 Judge。
2. 增加真实业务文档。
3. 增加节点级 Recall、MRR 和 nDCG。
4. 每个核心用例重复运行 3-5 次。
5. 增加人工抽检和用户满意度。

## 八、工程与生产化

### Q33：如果文档有一百万篇怎么办？

当前内存 BM25 和启动重建不适合。

生产方案需要：

- 外部向量库和关键词索引。
- 独立索引任务队列。
- 文档分区和租户隔离。
- 异步增量更新。
- 缓存和分层检索。
- 限流、成本控制和 P95 延迟监控。

### Q34：并发请求怎么处理？

服务层为每次请求创建独立 Workflow，检索通过线程池避免阻塞事件循环。

但当前还没有完善的并发限流、任务队列和多副本一致性，生产环境需要补齐。

### Q35：如何控制成本？

- 简单问题使用 standard。
- 复杂问题使用 multi-query 或 native。
- 缓存查询计划。
- 减少不必要的模型调用。
- 对证据数量和上下文长度设上限。

### Q36：最难的部分是什么？

不是接入模型，而是拆开三个问题：

- 检索是否正确。
- 答案是否忠实。
- 引用是否精确。

例如最终答案分很高时，Evidence F1 仍可能不高，说明生成能力掩盖了检索噪声。

### Q37：如果只能保留一个策略？

保留 `multi_query`，因为复杂文档问题更依赖召回覆盖。

如果是低延迟聊天入口，则保留 `standard`，复杂问题再升级。

## 九、收尾问题

### Q38：Document、Node、NodeWithScore 和 QueryBundle 分别是什么？

`Document` 是原始文档，保存全文和文档级 metadata。

`Node` 是切分、检索和转换单位。当前项目主要使用保存句子窗口的 `TextNode`。

`NodeWithScore` 是 Retriever 返回的节点加相关度。

`QueryBundle` 封装查询字符串和其他查询信息，在 Retriever、Postprocessor 和 QueryEngine 之间传递。

### Q39：Index 和 QueryEngine 有什么区别？

Index 负责组织和存储 Node，例如 `VectorStoreIndex` 或 `SummaryIndex`。

QueryEngine 是端到端查询接口，通常会组合查询转换、Retriever、Postprocessor 和 Response Synthesizer。

所以 Index 是知识结构，QueryEngine 是完成查询的组件。

### Q40：Retriever、Postprocessor、Synthesizer 的分工是什么？

- Retriever 找候选 Node。
- Postprocessor 过滤、重排、补上下文或压缩。
- Synthesizer 根据 Node 生成最终答案。

把三者拆开，才能分别评测召回质量、上下文质量和生成质量。

### Q41：Workflow Context 有什么作用？

Context 用于保存运行状态、读取共享数据、写事件流和管理 Workflow 运行。

当前项目主要把业务状态放在 typed event 上，用 Context 发中间事件。复杂 Agent 或多 Step 长任务可以把更多状态放到 Context。

### Q42：为什么没有使用 AgentWorkflow？

当前流程是固定的文档问答主链路，用自定义 Workflow 更直接。

只有在需要多 Agent handoff、不同角色权限、人工审批或动态角色选择时，AgentWorkflow 才更有价值。

### Q43：为什么没有使用 PropertyGraphIndex？

当前演示语料没有稳定的实体和关系结构，建图不会带来明显收益。

如果问题需要多跳关系推理，例如企业、合同、人物和产品关系，PropertyGraphIndex 才更合适。

### Q44：LlamaIndex 的可观测性怎么做？

可以从三层做：

- Workflow 中间事件。
- QueryEngine metadata 和 `source_nodes`。
- LlamaIndex callback/instrumentation 以及外部 tracing。

当前项目已经记录检索模式、查询、Node ID、路由引擎和延迟，但还没有完整 trace、Token 成本和失败率看板。

### Q45：项目中遇到过什么 LlamaIndex 兼容问题？

有两个：

第一，DeepSeek 的未知模型名会让普通 OpenAI LLM 元数据查询失败，所以使用 `OpenAILike` 并显式配置 context window。

第二，官方 Question Generator 包版本冲突，所以只自定义 `BaseQuestionGenerator`，保留 SubQuestionQueryEngine 的调度和汇总。

### Q46：为什么不同时使用 QueryPipeline、Workflow 和 AgentWorkflow？

三者解决的问题不同：

- QueryPipeline 适合检索和生成 DAG。
- Workflow 适合事件驱动业务状态机。
- AgentWorkflow 适合多 Agent 动态协作。

当前主流程是事件驱动的文档问答，所以使用 Workflow；原生 QueryEngine 内部已经承担检索和生成 DAG，不需要再额外包一层 QueryPipeline。

### Q47：怎样证明你理解框架，而不是只会拼 API？

可以从三个方面证明：

1. 能解释每个抽象负责什么，以及为什么选择它。
2. 能在兼容问题出现时只替换扩展点，而不重写整个框架。
3. 能说明哪些高级组件没有使用、适用条件和迁移路径。

### Q48：这个项目最能体现你的什么能力？

体现我能把框架能力转成工程链路：

- 用 LlamaIndex 组织数据和 Query Engine。
- 用 Workflow 表达分支和失败。
- 用引用和拒答控制可信度。
- 用评测区分检索和生成问题。
- 能说明 Demo 和生产系统的差距。

### Q49：如果面试官指出“这只是 Demo”，怎么回答？

我会认同，并说明边界：

> 对，它的价值是验证架构和取舍，不是证明生产准确率。当前最缺的是真实业务语料、独立 Judge、节点级检索指标和生产索引。下一步会先补这些，而不是继续增加页面功能。

### Q50：用一句话结束项目介绍

这是一个用 LlamaIndex Workflows 编排的文档问答 Agent，重点不是让模型多回答几道题，而是让答案可追溯、检索可评价、失败可解释。
