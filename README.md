# ZhengwuSystem01

## 🚀 Intelligent Government Hotline & Ticket Processing System

基于 **AutoGen + LangGraph + RAG + Ollama** 构建的智能政务热线与工单处理平台。

本项目面向 12345 市民热线、政务服务大厅、政策咨询与智能工单流转场景，融合大语言模型、多智能体协作、知识库检索和工单管理能力，实现从用户咨询到工单处理的完整业务闭环。

---

# ✨ Features

## 🧠 政务知识库问答

支持基于政策法规和政务文件的智能问答：

* 政策法规咨询
* 办事指南查询
* 政务公开文件检索
* 多轮对话问答
* 语义搜索

知识库来源：

* PDF
* DOCX
* XLSX
* CSV

---

## 📚 RAG 检索增强生成

采用：

* ChromaDB
* Embedding Model
* Semantic Search

构建政务知识库。

知识库包含：

* 山东人大公报
* 山东省人民公报
* 山东政务热线管理办法
* 公共数据资源管理办法
* 热线工单数据
* 政务服务事项清单

---

## 🤖 Multi-Agent Architecture

系统结合：

### AutoGen

负责：

* 多智能体协作
* Agent 通信
* 智能决策

### LangGraph

负责：

* 工作流编排
* 状态管理
* 节点路由
* 工单处理流程

---

## 🎫 智能工单系统

支持：

* 工单创建
* 工单分类
* 部门分派
* 工单跟踪
* 办理记录管理

适用于：

* 城市管理
* 市场监管
* 教育
* 医保
* 人社
* 交通运输
* 政务服务

等业务场景。

---

## 🔒 本地大模型部署

通过 Ollama 运行本地模型：

支持：

* Qwen
* DeepSeek
* Llama
* Gemma

特点：

* 数据不出本地
* 私有化部署
* 支持离线运行

---

# 🏗 System Architecture

```text
                           User
                             │
                             ▼

                      Frontend UI
                             │
                             ▼

                AutoGen + LangGraph
                     Agent Layer
                             │
       ┌─────────────────────┼─────────────────────┐
       │                     │                     │

       ▼                     ▼                     ▼

 Knowledge Agent      Retrieval Agent      Ticket Agent

       │                     │                     │
       ▼                     ▼                     ▼

   ChromaDB            Ollama LLM          Ticket System

       │
       ▼

 Government Knowledge Base
```

---

# 📂 Project Structure

```text
zhengwusystem01
│
├── complaint_graph.py
├── langgraph_government_hotline.py
├── langgraph_ticket_agent.py
├── qa.py
│
├── retrieval_server.py
├── rebuild_full_kb.py
│
├── requirements.txt
│
├── Dockerfile.complaint
├── Dockerfile.retrieval
├── Dockerfile.ollama
│
├── docker-compose.yml
├── docker-compose.ollama.yml
│
├── nginx.conf
│
├── front/
│   └── index.html
│
├── frontend/
│   └── index.html
│
├── ticket_system/
│   ├── main.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── ticket_api_openapi.json
│
├── data/
│   ├── policy_only/
│   └── 市民热线政务系统/
│
├── chroma_db_policy/
├── chroma_db_gov/
│
└── ollama_data/
```

---

# ⚙️ Core Components

## retrieval_server.py

知识库检索服务。

功能：

* 向量检索
* 相似度搜索
* RAG Context 返回

---

## rebuild_full_kb.py

知识库构建工具。

功能：

* 文档解析
* 文本切分
* Embedding 生成
* ChromaDB 写入

---

## langgraph_government_hotline.py

政务热线 Agent。

负责：

* 用户咨询处理
* 知识库问答
* 工单触发

---

## langgraph_ticket_agent.py

工单处理 Agent。

负责：

* 工单生成
* 工单分类
* 工单流转

---

## complaint_graph.py

投诉工单工作流。

实现：

* 节点状态管理
* 流程路由
* 工单闭环处理

---

## ticket_system

独立工单服务。

提供：

* REST API
* 工单管理
* 状态维护

---

# 🚀 Quick Start

## 1. Clone Repository

```bash
git clone git@github.com:zhaomuzhi76-pixel/zhengwusystem01.git

cd zhengwusystem01
```

---

## 2. Create Virtual Environment

Linux / WSL

```bash
python -m venv agent_dev

source agent_dev/bin/activate
```

Windows

```bash
agent_dev\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Start Ollama

```bash
ollama serve
```

Download model:

```bash
ollama pull qwen3
```

or

```bash
ollama pull deepseek-r1
```

---

## 5. Build Knowledge Base

```bash
python rebuild_full_kb.py
```

---

## 6. Start Retrieval Service

```bash
python retrieval_server.py
```

---

## 7. Start Government Agent

```bash
python langgraph_government_hotline.py
```

---

# 🐳 Docker Deployment

启动所有服务：

```bash
docker compose up -d
```

或者：

```bash
docker compose -f docker-compose.ollama.yml up -d
```

---

# 📊 Workflow

```text
User Question
      │
      ▼

Intent Analysis
      │
      ▼

Knowledge Retrieval
      │
      ▼

LLM Reasoning
      │
      ▼

Answer Generation
      │
      ▼

Need Ticket ?
      │
 ┌────┴────┐
 │         │
No        Yes
 │         │
 ▼         ▼

Answer   Create Ticket
             │
             ▼

      Department Routing
             │
             ▼

        Ticket Closure
```

---

# 📌 Notes

以下目录属于运行时数据，不建议提交到 Git：

```text
chroma_db_policy/
chroma_db_gov/
ollama_data/
```

这些内容可通过重新构建知识库或重新下载模型生成。

---

# 🛣 Roadmap

* [ ] MCP Tool Integration
* [ ] Multi-Agent Dashboard
* [ ] Redis Event Bus
* [ ] Voice Interaction
* [ ] Knowledge Base Management UI
* [ ] Digital Human Integration
* [ ] Workflow Visualization
* [ ] Streaming Response
* [ ] Multi-Model Routing

---

# 🤝 Contributing

欢迎提交：

* Issues
* Pull Requests
* Feature Requests

共同完善政务智能服务平台。

---

# 📜 License

MIT License

---

# 👨‍💻 Author

GitHub: https://github.com/zhaomuzhi76-pixel

如果这个项目对你有帮助，欢迎 Star ⭐





