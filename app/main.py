import sqlite3
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import config
from core.conversation import ConversationManager
from services.langchain_service import LangChainChatService
from services.rag_service import RagChatService


app = FastAPI(title="智能客服系统", version="1.0.0")
conversation_manager = ConversationManager(max_history=config.MAX_HISTORY)

if config.DEEPSEEK_API_KEY:
    llm_service = LangChainChatService(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.BASE_URL,
        model=config.DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
    )
else:
    llm_service = None
    print("未设置 DEEPSEEK_API_KEY，当前使用本地知识库检索模式")

rag_service = RagChatService(llm_service, conversation_manager)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str | None = None
    temperature: float = Field(0.3, ge=0, le=2)


@app.get("/")
def root():
    return {"code": 0, "msg": "success", "data": {"service": "智能客服系统"}}


@app.get("/health")
def health():
    return {
        "code": 0,
        "msg": "success",
        "data": {
            "status": "healthy",
            "mode": rag_service.mode,
            "knowledge_count": rag_service.vector_store.count(),
        },
    }


@app.post("/api/chat")
def chat_api(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    try:
        answer, sources = rag_service.rag_chat(
            session_id=session_id,
            message=request.message,
            temperature=request.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"对话服务异常：{exc}") from exc

    return {
        "code": 0,
        "msg": "success",
        "data": {
            "reply": answer,
            "session_id": session_id,
            "mode": rag_service.mode,
            "sources": sources,
        },
    }


@app.post("/api/chat/reset")
def reset_chat(session_id: str):
    conversation_manager.clear_session(session_id)
    return {"code": 0, "msg": "会话历史已重置", "data": {"session_id": session_id}}


@app.get("/api/knowledge/embedding-metadata")
def embedding_metadata():
    database_path = Path(config.CHROMA_DB_DIR) / "chroma.sqlite3"
    if not database_path.exists():
        raise HTTPException(status_code=404, detail="Chroma 数据库文件不存在")

    with sqlite3.connect(database_path) as connection:
        columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(embedding_metadata)")
        ]
        rows = connection.execute(
            "SELECT * FROM embedding_metadata LIMIT 200"
        ).fetchall()
        total = connection.execute(
            "SELECT COUNT(*) FROM embedding_metadata"
        ).fetchone()[0]

    return {
        "code": 0,
        "msg": "success",
        "data": {
            "table": "embedding_metadata",
            "total": total,
            "columns": columns,
            "rows": rows,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.HOST, port=config.PORT)
