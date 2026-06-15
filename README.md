# 政务热线智能问答与工单处理系统（ZhengwuSystem01）

## 项目简介

ZhengwuSystem01 是一个基于大语言模型（LLM）、RAG（Retrieval-Augmented Generation）和 LangGraph Agent 构建的政务热线智能服务平台。

系统结合政务知识库、政策法规库和工单流转机制，实现：

* 政务政策智能问答
* 政务知识检索增强（RAG）
* 市民热线咨询处理
* 工单自动分类与流转
* 多轮对话 Agent 决策
* 本地大模型私有化部署

适用于：

* 12345 市民热线
* 政务服务大厅
* 智慧城市平台
* 政策法规智能助手
* 企业内部知识库问答

---

## 核心功能

### 1. 政务知识库问答

基于 Chroma Vector Database 构建向量知识库：

* 政策法规
* 政府公告
* 政务公开文件
* 办事指南

支持：

* 语义检索
* 相似度召回
* RAG 增强回答

---

### 2. 智能热线客服

模拟 12345 热线场景：

用户问题：

> 我的营业执照怎么办理？

系统自动：

1. 检索政策知识库
2. 生成标准回答
3. 判断是否需要转工单
4. 输出处理建议

---

### 3. LangGraph Agent

系统采用 LangGraph 构建智能工作流。

支持：

* 问题分类
* 知识检索
* 工单生成
* 工单分派
* 多步骤决策

Agent 能够根据用户问题动态选择处理路径。

---

### 4. 工单系统

工单模块支持：

* 工单创建
* 工单分类
* 部门分派
* 状态跟踪
* 办理记录

适用于：

* 城管
* 市场监管
* 住建
* 教育
* 医保
* 人社

等政府业务场景。

---

### 5. 本地大模型部署

支持：

* Ollama
* Qwen
* DeepSeek
* Llama 系列模型

实现：

* 数据不出本地
* 私有化部署
* 可离线运行

---

## 系统架构

```text
用户
 │
 ▼
前端 Web
 │
 ▼
LangGraph Agent
 │
 ├── 知识库检索
 │      │
 │      ▼
 │   ChromaDB
 │
 ├── 大模型推理
 │      │
 │      ▼
 │    Ollama
 │
 └── 工单处理
        │
        ▼
   Ticket System
```

---

## 项目结构

```text
zhengwusystem01
│
├── front/
├── frontend/
│
├── ticket_system/
│
├── data/
│
├── langgraph_government_hotline.py
├── langgraph_ticket_agent.py
├── retrieval_server.py
├── rebuild_full_kb.py
│
├── Dockerfile.complaint
├── Dockerfile.ollama
├── Dockerfile.retrieval
│
├── docker-compose.yml
├── docker-compose.ollama.yml
│
└── requirements.txt
```

---

## 快速开始

### 1. 克隆项目

```bash
git clone git@github.com:zhaomuzhi76-pixel/zhengwusystem01.git

cd zhengwusystem01
```

### 2. 创建虚拟环境

```bash
python -m venv agent_dev

source agent_dev/bin/activate
```

Windows：

```bash
agent_dev\Scripts\activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 启动 Ollama

```bash
ollama serve
```

拉取模型：

```bash
ollama pull qwen3
```

### 5. 构建知识库

```bash
python rebuild_full_kb.py
```

### 6. 启动检索服务

```bash
python retrieval_server.py
```

### 7. 启动 Agent

```bash
python langgraph_government_hotline.py
```

---

## Docker 部署

启动服务：

```bash
docker compose up -d
```

或：

```bash
docker compose -f docker-compose.ollama.yml up -d
```

---

## 注意事项

以下目录不会提交到 Git：

```text
chroma_db_policy/
chroma_db_gov/
ollama_data/
```

这些属于运行时数据，可通过重新构建自动生成。

---

## 技术栈

* Python
* LangGraph
* LangChain
* ChromaDB
* Ollama
* Qwen
* Docker
* FastAPI
* SQLite
* React

---

## 未来规划

* Web 管理后台
* 工单审批流
* 多知识库管理
* MCP 工具调用
* 数字人接入
* 多模型路由
* Redis 消息总线
* 实时事件流

---

## License

MIT License

---

## 作者

GitHub: zhaomuzhi76-pixel

欢迎提交 Issue、PR 或进行技术交流。
