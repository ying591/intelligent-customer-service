import os
from pathlib import Path

from dotenv import load_dotenv


APP_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
load_dotenv(APP_DIR.parent / ".env")


class Config:
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    BASE_URL = os.getenv("BASE_URL", "https://api.deepseek.com/v1")
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "8000"))
    MAX_HISTORY = int(os.getenv("MAX_HISTORY", "20"))

    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    KNOWLEDGE_BASE_DIR = os.getenv(
        "KNOWLEDGE_BASE_DIR", str(APP_DIR / "knowledge_base")
    )
    CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", str(APP_DIR / "chroma_db"))
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))


config = Config()
