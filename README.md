# HGU_FastAPI 智能客服系统

基于 FastAPI、Streamlit、LangChain、Chroma 和 BGE 模型构建的智能客服项目，支持企业知识库检索增强问答（RAG），并可选接入 DeepSeek 大模型生成回答。

## 技术栈

| 层级 | 技术 | 用途 |
| --- | --- | --- |
| Web 框架 | FastAPI | 提供后端 API 服务 |
| ASGI 服务器 | Uvicorn | 运行 FastAPI 应用 |
| 前端 | Streamlit | 智能客服对话与数据展示页面 |
| 大模型 | DeepSeek | 可选的对话生成服务，兼容 OpenAI 接口 |
| 编排框架 | LangChain | Prompt 模板与大模型调用 |
| 向量数据库 | Chroma | 知识文档向量化存储与持久化 |
| 向量模型 | BAAI/bge-small-zh-v1.5 | 中文文本语义向量转换 |
| 数据校验 | Pydantic | API 请求参数校验 |
| 配置管理 | python-dotenv | 加载 `.env` 环境变量 |

## 项目功能

- RAG 知识库问答：先检索企业知识，再返回有依据的回答。
- 多轮对话：按会话 ID 保存对话历史，支持重置会话。
- 检索依据展示：可查看命中的知识文本、距离和 metadata。
- 知识库管理：支持 TXT、Markdown、Word 和 PDF 文档加载。
- Chroma 持久化：重启应用后，向量知识库数据仍然保留。
- 数据表查看：直接展示 Chroma SQLite 中的 `embedding_metadata` 数据。
- 本地检索模式：未配置 DeepSeek API Key 时，仍可使用知识库检索功能。

## 项目结构

```text
day06/
├── app/
│   ├── main.py                    # FastAPI 入口
│   ├── config.py                  # 项目配置
│   ├── core/                      # 会话历史管理
│   ├── prompts/                   # 系统提示词
│   ├── rag/                       # 知识加载与向量检索
│   ├── services/                  # RAG 与 LangChain 服务
│   ├── knowledge_base/            # 企业知识文件
│   ├── test_chroma_basic.py       # 练习1：Chroma 基础增删查
│   ├── test_rag_full.py           # 练习2：metadata 检索验证
│   └── test_knowledge_update.py   # 练习3：知识库更新验证
├── frontend/
│   └── streamlit_app.py           # Streamlit 前端
├── 作业截图/                      # 作业运行截图
├── requirements.txt               # Python 依赖
└── README.md                      # 项目说明
```

## 环境要求

- Windows 10/11
- Python 3.11
- 可选：DeepSeek API Key

## 安装依赖

在项目根目录执行：

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 配置 DeepSeek（可选）

在项目根目录创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=你的真实API密钥
DEEPSEEK_MODEL=deepseek-chat
BASE_URL=https://api.deepseek.com/v1
```

请勿将真实 API Key 提交到公开仓库。未配置该密钥时，系统自动使用本地知识库检索模式。

## 启动项目

### 1. 启动 FastAPI 后端

```powershell
cd app
..\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 18000
```

后端健康检查地址：

```text
http://127.0.0.1:18000/health
```

### 2. 启动 Streamlit 前端

在新的终端中返回项目根目录，执行：

```powershell
venv\Scripts\python.exe -m streamlit run frontend\streamlit_app.py --server.port 8501
```

浏览器访问：

```text
http://127.0.0.1:8501
```

## 运行练习测试

在项目根目录执行：

```powershell
venv\Scripts\python.exe app\test_chroma_basic.py
venv\Scripts\python.exe app\test_chroma_basic.py --verify-only
venv\Scripts\python.exe app\test_rag_full.py
venv\Scripts\python.exe app\test_knowledge_update.py
```

测试覆盖 Chroma 增删查、持久化、metadata 返回、知识库从 87 条更新到 89 条，以及新旧问题的检索验证。

## 作业截图

- [Streamlit 前端主页面](作业截图/01_streamlit_main.png)
- [RAG 知识库对话记录](作业截图/02_rag_chat.png)
- [Chroma embedding_metadata 数据](作业截图/03_embedding_metadata.png)
