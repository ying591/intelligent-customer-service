from typing import Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from config import config


class VectorStore:
    """使用 BGE 模型的 Chroma 持久化向量库。"""

    def __init__(self, collection_name: str = "knowledge"):
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
        self.bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.bge_embedding,
        )
        print(f"Chroma 集合就绪：{collection_name}（{self.collection.count()} 条）")

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
    ):
        existing_count = self.collection.count()
        ids = [f"doc_{existing_count + i}" for i in range(len(documents))]
        self.collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )
        print(f"已添加 {len(documents)} 条到 Chroma")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
        )
        output = []
        for i in range(len(results["documents"][0])):
            output.append({
                "text": results["documents"][0][i],
                "distance": results["distances"][0][i],
                "id": results["ids"][0][i],
                "metadata": results["metadatas"][0][i] or {},
            })
        return output

    def clear(self):
        all_ids = self.collection.get()["ids"]
        if all_ids:
            self.collection.delete(ids=all_ids)
            print(f"已清空 {len(all_ids)} 条")

    def count(self) -> int:
        return self.collection.count()

    def get_all(self) -> List[str]:
        return self.collection.get()["documents"]
