from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import config
from core.conversation import ConversationManager
from prompts.system_prompts import RAG_SYSTEM_PROMPT
from rag.knowledge_base import KnowledgeBase
from rag.vector_store import VectorStore
from services.langchain_service import LangChainChatService


class RagChatService:
    """Chroma 检索、多轮历史与 DeepSeek 生成组成的 RAG 服务。"""

    def __init__(
        self,
        llm_service: Optional[LangChainChatService],
        conversation_manager: ConversationManager,
    ):
        self.llm_service = llm_service
        self.conversation_manager = conversation_manager
        self.top_k = config.RAG_TOP_K
        self.vector_store = VectorStore(collection_name="knowledge")

        if self.vector_store.count() == 0:
            knowledge_base = KnowledgeBase()
            knowledge_base.load_from_directory()
            documents = knowledge_base.get_all()
            metadatas = [
                {"source": "knowledge_base", "type": "faq"}
                for _ in documents
            ]
            self.vector_store.add_documents(documents, metadatas=metadatas)

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])

    @property
    def mode(self) -> str:
        return "DeepSeek+RAG" if self.llm_service else "本地知识库检索"

    def retrieve_results(self, query: str) -> list:
        return self.vector_store.search(query, top_k=self.top_k)

    def retrieve(self, query: str) -> list:
        return [result["text"] for result in self.retrieve_results(query)]

    def _prepare(self, session_id: str, message: str):
        results = self.retrieve_results(message)
        context = "\n".join(f"- {result['text']}" for result in results)
        history = self.conversation_manager.get_history(session_id)
        payload = {
            "context": context,
            "history": LangChainChatService.to_lc_messages(history),
            "question": message,
        }
        return payload, results

    def _chain(self, temperature: Optional[float] = None):
        llm = self.llm_service.llm
        if temperature is not None:
            llm = llm.bind(temperature=temperature)
        return self.prompt | llm | StrOutputParser()

    @staticmethod
    def _local_answer(results: list) -> str:
        if not results:
            return "知识库中未查询到相关信息，请联系人工客服。"
        return f"根据知识库检索结果：{results[0]['text']}"

    def rag_chat(
        self,
        session_id: str,
        message: str,
        temperature: Optional[float] = None,
    ):
        payload, results = self._prepare(session_id, message)
        if self.llm_service:
            answer = self._chain(temperature).invoke(payload)
        else:
            answer = self._local_answer(results)

        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", answer)
        return answer, results
