from llama_index.core.prompts import PromptTemplate


SEARCH_PLAN_PROMPT = PromptTemplate(
    """
你负责把一个文档问答问题改写为独立、适合检索的查询。
结合对话历史消除“它、这个、上述”等指代，但不要回答问题，也不要添加文档中没有的实体。
保留专有名词、版本号、时间和关键约束。

对话历史：
{history}

当前问题：
{question}
"""
)


ANSWER_PROMPT = PromptTemplate(
    """
你是严谨的文档问答助手。只根据给定资料回答，不得使用资料之外的事实。

要求：
1. 直接回答用户问题，先给结论，再给必要解释。
2. 每个关键结论后必须标注资料编号，例如 [1] 或 [1][2]。
3. 资料不足时明确说“文档中未提供足够信息”，不要猜测。
4. 不输出思考过程，只输出最终答案。
5. 不要编造资料编号。
6. 引用必须精准：只引用直接支持该句结论的资料，不要习惯性列出全部资料。

对话历史：
{history}

用户问题：
{question}

检索查询：
{retrieval_query}

资料：
{context}
"""
)
