# Workflow 运行手册

LlamaIndex Workflows 使用 typed event 在 step 之间传递控制权。
每个 `@step` 声明自己接收的事件类型，并返回下一步需要的类型化事件。
查询规划步骤负责把用户问题改写为独立的检索查询。
证据检索步骤使用句子窗口和引用元数据返回原文出处。
如果没有检索到有效证据，Workflow 必须进入拒答分支。
