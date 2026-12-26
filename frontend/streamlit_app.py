import uuid

import requests
import streamlit as st


API_URL = "http://127.0.0.1:18000"

st.set_page_config(page_title="智能客服系统", page_icon=None, layout="wide")
st.title("智能客服系统")
st.caption("FastAPI + RAG + Chroma + BGE + DeepSeek")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "您好，我是智能客服。可以咨询订单、物流、退换货、会员权益和产品信息。",
        "sources": [],
    }]

with st.sidebar:
    st.header("系统设置")
    st.write(f"会话 ID：{st.session_state.session_id}")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()["data"]
        st.success("后端服务正常")
        st.write(f"运行模式：{health['mode']}")
        st.write(f"知识库文档：{health['knowledge_count']} 条")
    except Exception:
        st.error("后端服务未启动")

    if st.button("重置对话", use_container_width=True):
        requests.post(
            f"{API_URL}/api/chat/reset",
            params={"session_id": st.session_state.session_id},
            timeout=5,
        )
        st.session_state.messages = []
        st.rerun()

    st.subheader("示例问题")
    st.write("如何联系客服？")
    st.write("如何申请退款？")
    st.write("商品保修期多久？")

chat_tab, metadata_tab = st.tabs(["RAG 知识库对话", "向量知识库 embedding_metadata"])

with chat_tab:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources", [])
            if sources:
                with st.expander("查看检索来源与 metadata"):
                    for index, source in enumerate(sources, 1):
                        st.write(f"来源 {index}：{source['text']}")
                        st.json(source["metadata"])

    if prompt := st.chat_input("请输入您的问题"):
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "sources": [],
        })
        try:
            response = requests.post(
                f"{API_URL}/api/chat",
                json={
                    "message": prompt,
                    "session_id": st.session_state.session_id,
                    "temperature": 0.3,
                },
                timeout=90,
            )
            response.raise_for_status()
            data = response.json()["data"]
            st.session_state.messages.append({
                "role": "assistant",
                "content": data["reply"],
                "sources": data["sources"],
            })
        except Exception as exc:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"请求失败：{exc}",
                "sources": [],
            })
        st.rerun()

with metadata_tab:
    st.subheader("Chroma SQLite 数据表：embedding_metadata")
    try:
        response = requests.get(
            f"{API_URL}/api/knowledge/embedding-metadata",
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()["data"]
        st.write(f"记录总数：{data['total']}，当前显示前 {len(data['rows'])} 条")
        rows = [dict(zip(data["columns"], row)) for row in data["rows"]]
        st.dataframe(rows, use_container_width=True, height=600)
    except Exception as exc:
        st.error(f"metadata 读取失败：{exc}")
