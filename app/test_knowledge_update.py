from rag.knowledge_base import KnowledgeBase
from rag.vector_store import VectorStore


METADATA = {"source": "knowledge_base", "type": "faq"}
NEW_DOCUMENTS = [
    "如何申请退款？退货审核通过后，3-5个工作日内退款到原支付账户。",
    "商品保修期多久？整机保修一年，主要部件保修两年，保修期内非人为损坏可免费维修。",
]
NEW_QUERIES = {
    "如何申请退款？": NEW_DOCUMENTS[0],
    "商品保修期多久？": NEW_DOCUMENTS[1],
}


def synchronize(vs, documents):
    vs.clear()
    metadatas = [METADATA.copy() for _ in documents]
    vs.add_documents(documents, metadatas=metadatas)


def main():
    kb = KnowledgeBase()
    kb.load_from_directory()
    updated_documents = kb.get_all()
    original_documents = [
        document for document in updated_documents
        if document not in NEW_DOCUMENTS
    ]

    assert len(original_documents) == 87, f"原知识库应为 87 条，实际 {len(original_documents)} 条"
    assert len(updated_documents) == 89, f"更新后应为 89 条，实际 {len(updated_documents)} 条"

    vs = VectorStore(collection_name="knowledge")

    synchronize(vs, original_documents)
    print(f"更新前 count：{vs.count()}")
    assert vs.count() == 87

    synchronize(vs, updated_documents)
    print(f"更新后 count：{vs.count()}")
    assert vs.count() == 89

    for query, expected_document in NEW_QUERIES.items():
        result = vs.search(query, top_k=1)[0]
        print(f"\n新问题：{query}\n命中：{result['text']}")
        assert result["text"] == expected_document, f"新问题未命中新增文档：{query}"

    old_query = "如何联系客服？"
    old_result = vs.search(old_query, top_k=1)[0]
    print(f"\n旧问题：{old_query}\n命中：{old_result['text']}")
    assert "400-123-4567" in old_result["text"], "旧问题检索失败"

    print("\n练习 3 验收通过：count 从 87 增至 89，新旧问题均能正确检索")


if __name__ == "__main__":
    main()
