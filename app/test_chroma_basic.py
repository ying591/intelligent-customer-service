import argparse

import chromadb
from chromadb.utils import embedding_functions

from config import config


DB_PATH = "./chroma_db_test"
COLLECTION_NAME = "practice_kb"
DOCUMENTS = [
    "退货政策：7天内可无理由退货。",
    "换货政策：15天内可换货。",
    "发货时间：24小时内发货。",
]


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=bge_embedding,
    )
    return collection


def verify_persistence():
    collection = get_collection()
    count = collection.count()
    print(f"重启脚本后，{COLLECTION_NAME} 仍有 {count} 条数据")
    assert count == 2, f"持久化验证失败：预期 2 条，实际 {count} 条"
    print("持久化验证通过")


def run_exercise():
    collection = get_collection()

    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)
    print(f"清空后 count：{collection.count()}")

    collection.add(
        documents=DOCUMENTS,
        ids=["1", "2", "3"],
    )
    print(f"添加后 count：{collection.count()}")
    assert collection.count() == 3

    results = collection.query(
        query_texts=["怎么退货？"],
        n_results=2,
    )
    print("\n查询：怎么退货？")
    for index, document in enumerate(results["documents"][0], 1):
        distance = results["distances"][0][index - 1]
        print(f"[{index}] 距离 {distance:.4f}：{document}")

    assert results["documents"][0][0] == DOCUMENTS[0], "第一条不是退货政策"

    collection.delete(ids=["3"])
    print(f"\n删除发货政策后 count：{collection.count()}")
    assert collection.count() == 2
    print("练习 1 验收通过：count 从 3 变为 2，第一条检索结果为退货政策")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="只读取已有数据，用于重启后的持久化验证",
    )
    args = parser.parse_args()

    if args.verify_only:
        verify_persistence()
    else:
        run_exercise()
