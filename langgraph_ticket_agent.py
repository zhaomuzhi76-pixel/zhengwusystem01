import operator
from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# ---------- 1. 定义状态 ----------
class AgentState(TypedDict):
    messages: Annotated[List[Dict[str, str]], operator.add]
    intent: str
    collected_info: Dict[str, str]
    draft_ticket: Dict[str, Any]
    missing_fields: List[str]
    approved: bool

# ---------- 2. 初始化 RAG 组件 ----------
embedding_model = OllamaEmbeddings(model="qwen3-embedding:latest", base_url="http://localhost:11434")
vectorstore = Chroma(persist_directory="./chroma_db_gov", embedding_function=embedding_model)
llm = ChatOllama(model="qwen3.5:4b", base_url="http://localhost:11434", temperature=0.1)

def retrieve_and_generate(query: str) -> str:
    """检索相关文档并生成回答"""
    docs = vectorstore.similarity_search(query, k=5)
    if not docs:
        return "未找到相关信息。"
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"你是一个政务助手，请根据以下资料回答用户问题。\n\n资料：\n{context}\n\n问题：{query}\n\n回答："
    response = llm.invoke(prompt)
    return response.content

# ---------- 3. 节点函数 ----------
def classify_intent(state: AgentState):
    last_msg = state["messages"][-1]["content"]
    if any(kw in last_msg for kw in ["投诉", "噪音", "占道", "举报"]):
        intent = "complaint"
    elif any(kw in last_msg for kw in ["进度", "工单", "查询"]):
        intent = "query"
    else:
        intent = "consult"
    return {"intent": intent}

def retrieve_policy(state: AgentState):
    """咨询类直接检索并回答"""
    query = state["messages"][-1]["content"]
    answer = retrieve_and_generate(query)
    return {"messages": [{"role": "assistant", "content": answer}]}

def extract_info(state: AgentState):
    last_msg = state["messages"][-1]["content"]
    collected = state.get("collected_info", {})
    if "地址" in last_msg:
        collected["address"] = last_msg
    if "噪音" in last_msg:
        collected["complaint_type"] = "噪音扰民"
    missing = []
    if "address" not in collected:
        missing.append("地址")
    return {"collected_info": collected, "missing_fields": missing}

def ask_missing_info(state: AgentState):
    missing = state["missing_fields"]
    if not missing:
        return {"messages": []}
    question = f"请补充以下信息：{', '.join(missing)}。"
    return {"messages": [{"role": "assistant", "content": question}]}

def generate_draft_ticket(state: AgentState):
    info = state["collected_info"]
    draft = {
        "title": f"{info.get('complaint_type', '市民投诉')}",
        "description": f"地址：{info.get('address', '未知')}，详情：{state['messages'][-1]['content']}",
        "status": "待审核"
    }
    return {"draft_ticket": draft, "approved": False, "messages": [{"role": "assistant", "content": f"已生成工单草稿：{draft}"}]}

def human_approval(state: AgentState):
    print("\n=== 请审核以下工单 ===")
    print(state["draft_ticket"])
    decision = input("审核通过？(y/n): ").strip().lower()
    approved = decision == "y"
    if approved:
        return {"approved": True, "messages": [{"role": "assistant", "content": "工单已通过审核，将派发至相关部门。"}]}
    else:
        return {"approved": False, "messages": [{"role": "assistant", "content": "工单被驳回，请重新描述问题。"}]}

def dispatch_ticket(state: AgentState):
    print("派单成功！")
    return {"messages": [{"role": "assistant", "content": "工单已派发，处理编号：T202606110001。"}]}

# ---------- 4. 构建图 ----------
builder = StateGraph(AgentState)
builder.add_node("classify", classify_intent)
builder.add_node("retrieve", retrieve_policy)
builder.add_node("extract", extract_info)
builder.add_node("ask_missing", ask_missing_info)
builder.add_node("generate_draft", generate_draft_ticket)
builder.add_node("human_approval", human_approval)
builder.add_node("dispatch", dispatch_ticket)

builder.set_entry_point("classify")
builder.add_conditional_edges(
    "classify",
    lambda state: state["intent"],
    {
        "consult": "retrieve",
        "complaint": "extract",
        "query": "retrieve"
    }
)
builder.add_edge("retrieve", END)
builder.add_edge("extract", "ask_missing")
builder.add_conditional_edges(
    "ask_missing",
    lambda state: "extract" if state["missing_fields"] else "generate_draft"
)
builder.add_edge("generate_draft", "human_approval")
builder.add_conditional_edges(
    "human_approval",
    lambda state: "dispatch" if state["approved"] else END
)
builder.add_edge("dispatch", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ---------- 5. 运行 ----------
config = {"configurable": {"thread_id": "user_001"}}
print("智能工单助手已启动（输入 exit 退出）")
while True:
    user_input = input("\n市民: ")
    if user_input.lower() == "exit":
        break
    inputs = {"messages": [{"role": "user", "content": user_input}]}
    for event in graph.stream(inputs, config):
        for node, output in event.items():
            if "messages" in output:
                for msg in output["messages"]:
                    if msg["role"] == "assistant":
                        print(f"助手: {msg['content']}")
