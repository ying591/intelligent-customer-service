from rag.knowledge_base import KnowledgeBase
from rag.vector_store import VectorStore


METADATA = {"source": "knowledge_base", "type": "faq"}


def main():
    print("=" * 70)
    print("1. 加载知识库")
    print("=" * 70)
    kb = KnowledgeBase()
    kb.load_from_directory()
    print(f"知识库文档数：{kb.size()}")
    assert kb.size() == 89, f"预期 89 条，实际 {kb.size()} 条"

    print("\n" + "=" * 70)
    print("2. 同步到 Chroma，并写入 metadata")
    print("=" * 70)
    vs = VectorStore(collection_name="knowledge")
    vs.clear()
    documents = kb.get_all()
    metadatas = [METADATA.copy() for _ in documents]
    vs.add_documents(documents, metadatas=metadatas)
    assert vs.count() == 89

    print("\n" + "=" * 70)
    print("3. 检索与 metadata 验收")
    print("=" * 70)
    queries = ["怎么退货？", "会员有什么优惠？", "发货多久到？", "怎么联系客服？"]
    for query in queries:
        print(f"\n查询：{query}")
        results = vs.search(query, top_k=2)
        for index, result in enumerate(results, 1):
            print(f"[{index}] 距离：{result['distance']:.4f}")
            print(f"    文本：{result['text'][:80]}")
            print(f"    metadata：{result['metadata']}")
            assert result["metadata"]["source"] == "knowledge_base"
            assert result["metadata"]["type"] == "faq"

    print("\n练习 2 验收通过：每条检索结果均返回 source 和 type")


if __name__ == "__main__":
    main()
