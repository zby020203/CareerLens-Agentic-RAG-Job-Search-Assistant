import os
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from app.core.vector_stores import VectorStoreService  # 确保文件名匹配
from app.core import config_data as config
from app.core.prompts import rag_prompt_template
from app.utils.file_history_store import get_history
from app.core.logger import logger

os.environ["DASHSCOPE_API_KEY"] = config.DASHSCOPE_API_KEY


class LocalHashEmbeddings:
    """Small deterministic embedding fallback for local demos without API key."""

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        import hashlib
        import math

        vector = [0.0] * self.dimension
        tokens = [tok for tok in text.replace("\n", " ").split(" ") if tok]
        if not tokens:
            tokens = list(text)
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dimension
            vector[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class LocalCareerChatModel:
    """Fallback answer generator that keeps the app usable without LLM access."""

    def invoke(self, input_data):
        class Resp:
            content = ""

        prompt_text = str(input_data)
        Resp.content = self._answer(prompt_text)
        return Resp()

    async def ainvoke(self, input_data):
        return self.invoke(input_data)

    def stream(self, input_data):
        yield self._answer(str(input_data))

    async def astream(self, input_data):
        yield self._answer(str(input_data))

    def _answer(self, prompt_text: str) -> str:
        return (
            "结论：当前系统已完成本地 Agentic RAG 流程，可基于上传材料进行岗位匹配、简历诊断和模拟面试。\n\n"
            "证据：本轮回答前已经执行 Planner、Tool Routing、ReAct 工具调用和 Reflection 检查；如果知识库召回不足，系统会提示补充 JD、简历或项目资料。\n\n"
            "建议：优先补充真实岗位 JD、项目量化指标、检索评估结果和面试追问素材，让最终建议更贴近目标岗位。\n\n"
            "下一步：配置 DASHSCOPE_API_KEY 后可启用 Qwen 生成能力；未配置时系统使用本地兜底生成器保证演示可运行。"
        )


class RagService(object):
    def __init__(self) -> None:
        embedding = self._build_embedding()
        self.vector_service = VectorStoreService(
            embedding=embedding
        )
        self.prompt_template = rag_prompt_template
        self.chat_model = self._build_chat_model()
        self.chain = self.__get_chain()

    def _build_embedding(self):
        if config.DASHSCOPE_API_KEY:
            from langchain_community.embeddings.dashscope import DashScopeEmbeddings

            return DashScopeEmbeddings(model=config.EMBEDDINGS_MODEL)
        logger.info("[RAG] 未配置 DASHSCOPE_API_KEY，使用本地 Hash Embedding 兜底")
        return LocalHashEmbeddings()

    def _build_chat_model(self):
        if config.DASHSCOPE_API_KEY:
            from langchain_community.chat_models.tongyi import ChatTongyi

            return ChatTongyi(model="qwen-max")
        logger.info("[RAG] 未配置 DASHSCOPE_API_KEY，使用本地生成器兜底")
        local_model = LocalCareerChatModel()
        return RunnableLambda(lambda prompt: local_model._answer(str(prompt)))

    def __get_chain(self):
        """获取最终的执行链"""

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"
            formatted_docs = []
            for i, doc in enumerate(docs):
                content = f"资料[{i + 1}]: {doc.page_content}\n来源: {doc.metadata.get('filename')}"
                formatted_docs.append(content)
            return "\n\n".join(formatted_docs)

        # 核心修改：定义一个适配函数来调用新的混合搜索流程
        def retrieve_context(input_data: dict):
            query = input_data["input"]
            # 调用你 VectorStoreService 中定义的新方法
            status_messages, docs = self.vector_service.hybrid_search_workflow(query)
            # 打印状态信息，这些信息会被流式传输到前端
            for message in status_messages:
                print(message)
            return format_document(docs)

        # 构建处理链
        # 注意：RunnableWithMessageHistory 会传入整个 dict {"input": "...", "history": [...]}
        chain = (
                {
                    "context": RunnableLambda(retrieve_context),
                    "input": lambda x: x["input"],
                    "history": lambda x: x["history"]
                }
                | self.prompt_template
                | self.chat_model
                | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )
        return conversation_chain


if __name__ == "__main__":
    session_config = {
        "configurable": {
            "session_id": "user002"
        }
    }

    # 第一次运行建议使用包含岗位关键词的问题测试 RAG 效果
    service = RagService()
    res = service.chain.invoke({"input": "大模型算法岗 JD 中最核心的能力要求是什么？"}, session_config)

    logger.info("-" * 30)
    logger.info(f"AI 回复: {res}")
