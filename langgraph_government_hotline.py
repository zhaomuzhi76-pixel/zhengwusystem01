import operator
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint import MemorySaver
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
import json
import re

# 初始化本地 LLM（使用 qwen3.5:4b 避免超时，也可改为 9b）
llm = ChatOllama(model="qwen3.5:4b", base_url="http://localhost:11434", temperature=0.1)

# ------------------------------------------------------------
# 1. 定义状态（State）
# ------------------------------------------------------------
class ComplaintState(TypedDict):
    messages: Annotated[List[Dict[str, str]], operator.add]   # 对话历史
    intent: str                                               # 意图识别结果
    collected_info: Dict[str, str]                            # 已收集的投诉信息
    missing_fields: List[str]                                 # 缺失字段列表
    draft_ticket: Dict[str, Any]                              # 工单草稿
    approved: bool                                            # 人工审核是否通过
    ticket_id: Optional[str]                                  # 最终工单号

# ------------------------------------------------------------
# 2. 节点函数（业务逻辑）
# ------------------------------------------------------------
def classify_intent(state: ComplaintState):
    """意图识别：判断是否为投诉"""
    last_msg = state["messages"][-1]["content"]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个意图分类器。只输出以下单词之一，不要输出任何其他内容：complaint 或 other。"),
        ("human", "用户输入：{input}")
    ])
    chain = prompt | llm
    response = chain.invoke({"input": last_msg}).content.strip().lower()
    intent = "complaint" if "complaint" in response else "other"
    return {"intent": intent}

def extract_info(state: ComplaintState):
    """从用户消息中提取投诉关键信息（地址、类型等）"""
    last_msg = state["messages"][-1]["content"]
    collected = state.get("collected_info", {})
    
    # 使用简单规则提取（生产环境可用 LLM 结构化输出）
    if "地址" in last_msg or "小区" in last_msg or "路" in last_msg:
        # 简单的地址提取：取包含“地址”或“小区”的整句（演示用）
        import re
        addr_match = re.search(r'([^，,。]*地址[^，,。]*|[^，,。]*小区[^，,。]*)', last_msg)
        if addr_match:
            collected["address"] = addr_match.group(0)
    if "噪音" in last_msg or "扰民" in last_msg:
        collected["complaint_type"] = "噪音扰民"
    elif "油烟" in last_msg:
        collected["complaint_type"] = "油烟扰民"
    
    # 定义必填字段（示例）
    required = ["address", "complaint_type"]
    missing = [f for f in required if f not in collected]
    return {"collected_info": collected, "missing_fields": missing}

def ask_missing_info(state: ComplaintState):
    """生成提问，要求用户补充缺失信息"""
    missing = state["missing_fields"]
    if not missing:
        return {"messages": []}
    question = f"请您补充以下信息：{', '.join(missing)}。"
    return {"messages": [{"role": "assistant", "content": question}]}

def generate_draft_ticket(state: ComplaintState):
    """生成工单草稿（JSON 结构）"""
    info = state["collected_info"]
    draft = {
        "title": info.get("complaint_type", "市民投诉"),
        "description": f"地址：{info.get('address', '未知')}，详情：{state['messages'][-1]['content']}",
        "status": "pending"
    }
    return {"draft_ticket": draft, "approved": False}

def human_approval(state: ComplaintState):
    """人工介入节点 - 模拟审核（实际可改为 interrupt 等待真实人工）"""
    print("\n=== 请审核以下工单 ===")
    print(json.dumps(state["draft_ticket"], ensure_ascii=False, indent=2))
    decision = input("审核通过？(y/n): ").strip().lower()
    approved = decision == "y"
    if approved:
        return {"approved": True, "messages": [{"role": "assistant", "content": "工单已通过审核，将派发至相关部门。"}]}
    else:
        return {"approved": False, "messages": [{"role": "assistant", "content": "工单被驳回，请重新描述问题。"}]}

def dispatch_ticket(state: ComplaintState):
    """模拟派单：生成工单号并结束"""
    import uuid
    ticket_id = str(uuid.uuid4())[:8]
    print(f"派单成功！工单号：{ticket_id}")
    return {"ticket_id": ticket_id, "messages": [{"role": "assistant", "content": f"工单已派发，处理编号：{ticket_id}。"}]}

# ------------------------------------------------------------
# 3. 构建状态图（Graph）
# ------------------------------------------------------------
builder = StateGraph(ComplaintState)

# 添加节点
builder.add_node("classify", classify_intent)
builder.add_node("extract", extract_info)
builder.add_node("ask_missing", ask_missing_info)
builder.add_node("generate_draft", generate_draft_ticket)
builder.add_node("human_approval", human_approval)
builder.add_node("dispatch", dispatch_ticket)

# 设置入口
builder.set_entry_point("classify")

# 条件边：意图不是 complaint 则直接结束
builder.add_conditional_edges(
    "classify",
    lambda state: state["intent"],
    {
        "complaint": "extract",
        "other": END
    }
)

# 提取信息后 -> 询问缺失信息
builder.add_edge("extract", "ask_missing")

# 询问缺失信息后：如果有缺失则返回 extract 继续收集；否则生成工单
builder.add_conditional_edges(
    "ask_missing",
    lambda state: "extract" if state["missing_fields"] else "generate_draft"
)

# 生成工单后 -> 人工审核
builder.add_edge("generate_draft", "human_approval")

# 人工审核后：通过则派单，否则结束（可设计驳回后重填，本例简化为结束）
builder.add_conditional_edges(
    "human_approval",
    lambda state: "dispatch" if state["approved"] else END
)

# 派单后结束
builder.add_edge("dispatch", END)

# 编译图（启用 checkpointer 支持状态持久化和中断）
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ------------------------------------------------------------
# 4. 运行示例（与用户交互）
# ------------------------------------------------------------
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "user_12345"}}
    print("智能投诉助手已启动（输入 exit 退出）")
    
    while True:
        user_input = input("\n市民: ")
        if user_input.lower() == "exit":
            break
        inputs = {"messages": [{"role": "user", "content": user_input}]}
        # 流式执行，逐节点输出
        for event in graph.stream(inputs, config):
            for node, output in event.items():
                if "messages" in output:
                    for msg in output["messages"]:
                        if msg["role"] == "assistant":
                            print(f"助手: {msg['content']}")
                # 人工审核节点会触发 input()，无需额外处理
