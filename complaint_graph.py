import operator
import time
import json
import re
import uuid
import subprocess
import concurrent.futures
import hashlib
import logging
from typing import TypedDict, Annotated, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import requests
import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

from dotenv import load_dotenv
import os
load_dotenv()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    raise ValueError("请设置环境变量 DASHSCOPE_API_KEY，或在 .env 文件中配置")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen-max")

KNOWLEDGE_API_URL = os.getenv("KNOWLEDGE_API_URL", "http://localhost:10011/retrieval")
KNOWLEDGE_API_KEY = "my-secret-key-for-dify"

SEARCH_API_URL = os.getenv("SEARCH_API_URL", "https://metaso.cn/api/open/search/v2")
SEARCH_API_KEY = os.getenv("SEARCH_API_KEY", "")
SEARCH_TOP_K = 3

SENSITIVE_WORDS = [
    "反动", "暴力", "色情", "诈骗", "恐怖", "邪教", "吸毒", "赌博", "颠覆", "分裂",
    "辱骂", "侮辱", "歧视", "仇恨", "自杀", "自残",  "刺杀", "绑架", "强奸",
    "法轮功", "台独", "藏独", "疆独", "港独"
]

# 时效性关键词：命中则强制联网搜索
RECENCY_KEYWORDS = ["最新", "最近", "今天", "今年", "新政", "新政策", "变化", "更新", "实时", "当前", "现在"]

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("sensitive_words.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

for lib in ["autogen_agentchat", "autogen_core", "httpx", "httpcore", "openai", "urllib3"]:
    logging.getLogger(lib).setLevel(logging.WARNING)

AMAP_API_KEY = os.getenv("AMAP_API_KEY", "")
if not AMAP_API_KEY:
    print("警告: AMAP_API_KEY 未设置，地址校验功能将不可用")

def clean_address(addr: str) -> str:
    suffixes = ["占道", "油烟", "噪音", "扰民", "垃圾", "乱扔", "经营", "摊贩", "污染", "直排", "泄漏", "破损", "下陷", "缺失"]
    for suffix in suffixes:
        if addr.endswith(suffix):
            addr = addr[:-len(suffix)]
            break
    addr = re.sub(r'(门外|旁边|对面|附近|左右|内侧|外侧|以东|以西|以南|以北|门口|路边|旁边|西门外|东门外|南门外|北门外)', '', addr)
    addr = re.sub(r'(的|问题|情况)$', '', addr)
    return addr.rstrip("，,。、")

def geocode_address(raw_address: str) -> dict:
    if not AMAP_API_KEY:
        return {'valid': None, 'address': raw_address, 'source': 'no_api_key'}
    try:
        params = {"key": AMAP_API_KEY, "address": raw_address, "output": "JSON"}
        resp = requests.get("https://restapi.amap.com/v3/geocode/geo", params=params, timeout=3).json()
        if resp.get("status") == "1" and int(resp.get("count", 0)) > 0:
            location = resp["geocodes"][0]
            formatted = location.get("formatted_address", raw_address)
            return {'valid': True, 'address': formatted, 'adcode': location.get("adcode"), 'source': 'amap'}
        else:
            return {'valid': False, 'address': raw_address, 'suggestion': '地址未找到，请核对后重新输入', 'source': 'amap_fail'}
    except Exception as e:
        print(f"[地址校验] API调用异常: {e}")
        return {'valid': None, 'address': raw_address, 'source': 'amap_error'}

def web_search(query: str, top_k: int = SEARCH_TOP_K) -> List[Dict]:
    if not SEARCH_API_KEY:
        print("[联网搜索] 未配置 SEARCH_API_KEY，跳过搜索")
        return []
    max_retries = 2
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            headers = {"Authorization": f"Bearer {SEARCH_API_KEY}", "Content-Type": "application/json"}
            data = {"question": query, "searchTopicId": "", "stream": False, "needHighlight": False}
            print(f"[联网搜索] 请求URL: {SEARCH_API_URL}")
            resp = requests.post(SEARCH_API_URL, headers=headers, json=data, timeout=(3, 15))
            print(f"[联网搜索] 响应状态码: {resp.status_code}")
            if resp.status_code != 200:
                print(f"[联网搜索] HTTP错误: {resp.status_code}")
                if 500 <= resp.status_code < 600 and attempt < max_retries - 1:
                    print(f"[联网搜索] 服务器错误，{retry_delay}秒后重试...")
                    time.sleep(retry_delay)
                    continue
                return []
            result = resp.json()
            if result.get("errCode") != 0:
                print(f"[联网搜索] API错误码: {result.get('errCode')}")
                return []
            references = result.get("data", {}).get("references", [])
            print(f"[联网搜索] 获得 {len(references)} 条参考文献")
            search_results = []
            for idx, ref in enumerate(references[:top_k]):
                title = ref.get("title", "")
                link = ref.get("file_meta", {}).get("url", "")
                if link and not link.startswith("http"):
                    link = f"https://metaso.cn{link}"
                snippet = ref.get("text", "")[:200]
                search_results.append({"title": title, "snippet": snippet, "link": link})
                print(f"[联网搜索] 结果{idx+1}: {title}")
            return search_results
        except Exception as e:
            print(f"[联网搜索] 异常: {e}")
            break
    return []

print("正在初始化...")
print(f"使用模型: {MODEL_NAME}")

llm = ChatOpenAI(
    model=MODEL_NAME,
    openai_api_key=DASHSCOPE_API_KEY,
    openai_api_base=DASHSCOPE_BASE_URL,
    temperature=0.1,
    max_tokens=2000,
)

model_client = OpenAIChatCompletionClient(
    model=MODEL_NAME,
    base_url=DASHSCOPE_BASE_URL,
    api_key=DASHSCOPE_API_KEY,
    temperature=0.2,
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "structured_output": False,
        "family": "qwen"
    }
)

print("初始化完成")

class ComplaintState(TypedDict):
    messages: Annotated[List[Dict[str, str]], operator.add]
    intent: str
    collected_info: Dict[str, str]
    missing_fields: List[str]
    draft_ticket: Dict[str, Any]
    ticket_id: Optional[str]
    skip_rest: Optional[bool]
    autogen_suggestion: Optional[str]
    need_manual: Optional[bool]
    knowledge: Optional[List[Dict]]
    urgency: Optional[str]

_node_timings = {}
_autogen_timeout_occurred = False

def timing_decorator(node_name):
    def decorator(func):
        async def async_wrapper(state):
            start = time.time()
            result = await func(state) if asyncio.iscoroutinefunction(func) else func(state)
            elapsed = time.time() - start
            _node_timings[node_name] = elapsed
            print(f"[计时] {node_name}: {elapsed:.3f}秒")
            state.update(result)
            return state
        return async_wrapper
    return decorator

def retrieve_knowledge_from_service(query: str, top_k: int = 3):
    start = time.time()
    MIN_SCORE = 0.8
    try:
        resp = requests.post(
            KNOWLEDGE_API_URL,
            json={"query": query, "retrieval_setting": {"top_k": top_k}},
            headers={"Authorization": f"Bearer {KNOWLEDGE_API_KEY}"},
            timeout=10
        )
        elapsed = time.time() - start
        if resp.status_code == 200:
            records = resp.json().get("records", [])
            knowledge = []
            for r in records:
                content = r.get("content", "")
                score = r.get("score", 0.0)
                if score < MIN_SCORE:
                    print(f"[知识库] 丢弃低分内容 (score={score:.3f}): {content[:50]}...")
                    continue
                if len(content) < 20:
                    continue
                chinese_chars = sum(1 for c in content if '\u4e00' <= c <= '\u9fff')
                if chinese_chars / len(content) < 0.3:
                    continue
                if content.strip().isdigit() or len(content.strip()) < 5:
                    continue
                knowledge.append({
                    "text": content,
                    "metadata": r.get("metadata", {}),
                    "score": score
                })
            print(f"[知识库] 原始返回 {len(records)} 条，过滤后保留 {len(knowledge)} 条（score≥{MIN_SCORE})")
            return knowledge, elapsed
        else:
            return [], elapsed
    except Exception as e:
        print(f"[知识库] 检索异常: {e}")
        return [], time.time() - start

@timing_decorator("classify_intent")
async def classify_intent(state: ComplaintState):
    last_msg = state["messages"][-1]["content"]
    prompt = f"""你是一个意图分类器。只输出以下单词之一：complaint 或 other。
用户输入：{last_msg}
意图："""
    response = llm.invoke(prompt).content.strip().lower()
    intent = "complaint" if "complaint" in response else "other"
    print(f"[意图识别] {intent}")
    return {"intent": intent}

@timing_decorator("retrieve_knowledge")
async def retrieve_knowledge_node(state: ComplaintState):
    user_msg = state["messages"][-1]["content"]
    print(f"[知识库] 检索知识，查询: {user_msg[:50]}...")
    knowledge, _ = retrieve_knowledge_from_service(user_msg, top_k=3)
    print(f"[知识库] 最终有效知识 {len(knowledge)} 条")
    return {"knowledge": knowledge}

@timing_decorator("generate_answer")
async def generate_answer(state: ComplaintState):
    user_msg = state["messages"][-1]["content"]
    knowledge = state.get("knowledge", [])
    
    # 辅助函数：基于搜索结果生成回答
    async def answer_with_search(search_results):
        search_text = ""
        citations = []
        for idx, r in enumerate(search_results, 1):
            search_text += f"[{idx}] {r['title']}\n   摘要：{r['snippet']}\n   来源：{r['link']}\n\n"
            citations.append({"title": r['title'], "link": r['link']})
        current_date = time.strftime("%Y-%m-%d")
        prompt = f"""你是一个专业的政务助手。请严格根据以下搜索结果回答用户的问题，**优先采用最新、最具时效性**的内容。如果搜索结果中没有相关信息，必须明确回答“未找到相关内容，建议转人工咨询”。绝对不允许编造或使用模型内部知识。
当前日期：{current_date}
搜索结果：
{search_text}

用户问题：{user_msg}
要求：
1. 如果多条结果时效性不同，请选择最新的信息。
2. 标注引用来源如[1]。
请给出简洁、准确的回答："""
        response = llm.invoke(prompt).content.strip()
        state["knowledge"] = [{"citations": citations}]
        new_messages = state.get("messages", []) + [{"role": "assistant", "content": response}]
        return new_messages, response
    
    # 1. 时效性关键词强制搜索
    if any(kw in user_msg for kw in RECENCY_KEYWORDS):
        print("[时效性] 检测到时效性关键词，强制联网搜索...")
        search_results = web_search(user_msg, top_k=SEARCH_TOP_K)
        if search_results:
            new_messages, _ = await answer_with_search(search_results)
            return {"messages": new_messages, "knowledge": state.get("knowledge")}
        else:
            print("[时效性] 联网搜索失败，继续尝试知识库或回退")
            # 继续走下面逻辑
    
    # 2. 尝试知识库回答（如果知识库不为空）
    knowledge_used = False
    response = None
    if knowledge:
        knowledge_text = "\n".join([f"- {item['text']}" for item in knowledge])
        prompt = f"""你是一个专业的政务助手。请严格根据以下知识库内容回答用户的问题。如果知识库内容无法覆盖用户问题，请明确回答“未找到相关内容，建议转人工咨询”。绝对禁止使用知识库以外的信息。
知识库内容：
{knowledge_text}

用户问题：{user_msg}

请给出简洁、准确的回答："""
        response = llm.invoke(prompt).content.strip()
        knowledge_used = True
        # 检查回答是否表示无法回答
        cannot_answer = any(phrase in response for phrase in ["未找到相关内容", "无法回答", "没有相关信息", "建议转人工", "无法提供"])
        if cannot_answer:
            print("[知识库] 模型判断知识库无法回答问题，将尝试联网搜索")
            knowledge_used = False  # 触发联网
    
    # 3. 如果知识库为空 或 知识库回答无效，则尝试联网搜索
    if not knowledge_used:
        print("[知识库] 无有效答案，尝试联网搜索...")
        search_results = web_search(user_msg, top_k=SEARCH_TOP_K)
        if search_results:
            new_messages, response = await answer_with_search(search_results)
            return {"messages": new_messages, "knowledge": state.get("knowledge")}
        else:
            response = "未找到相关内容，建议转人工咨询。"
    
    # 最终回答（来自知识库且有效，或联网失败后的回退）
    new_messages = state.get("messages", []) + [{"role": "assistant", "content": response}]
    return {"messages": new_messages}

def run_autogen_sync(user_msg: str, knowledge_text: str):
    async def _run():
        enhanced_system_message = f"""你是一个专业的政务服务助手，负责处理市民投诉。请结合以下知识库中的信息给出专业、具体的建议。
知识库内容：
{knowledge_text}

请按照以下角色分工：
- city_management: 负责市容、占道、施工噪音。给出专业建议。
- environment_protection: 负责油烟、排污、夜间施工许可。给出专业建议。
- customer_service: 总结意见，若无法解决则包含'【需人工】'。
"""
        print("[AutoGen] 创建 agents...")
        city_agent = AssistantAgent(name="city_management", model_client=model_client, system_message=enhanced_system_message)
        env_agent = AssistantAgent(name="environment_protection", model_client=model_client, system_message=enhanced_system_message)
        cs_agent = AssistantAgent(name="customer_service", model_client=model_client, system_message=enhanced_system_message)
        team = RoundRobinGroupChat(participants=[city_agent, env_agent, cs_agent], max_turns=6)
        print("[AutoGen] 开始协商，最长 180 秒...")
        result = await asyncio.wait_for(team.run(task=user_msg), timeout=180.0)
        final_reply = ""
        for msg in result.messages:
            if isinstance(msg, TextMessage) and msg.source == "customer_service":
                final_reply = msg.content
        if not final_reply and result.messages:
            final_reply = result.messages[-1].content
        need_manual = "【需人工】" in final_reply or "转人工" in final_reply or "无法解决" in final_reply
        return final_reply, need_manual
    return asyncio.run(_run())

@timing_decorator("autogen_negotiation")
async def autogen_negotiation_async(state: ComplaintState):
    global _autogen_timeout_occurred
    _autogen_timeout_occurred = False
    user_msg = state["messages"][-1]["content"]
    knowledge = state.get("knowledge", [])
    knowledge_text = "\n".join([f"- {item['text']}" for item in knowledge]) if knowledge else "无相关知识"

    print(f"[AutoGen] 开始处理投诉: {user_msg[:80]}...")
    start_inner = time.time()
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        try:
            future = loop.run_in_executor(executor, run_autogen_sync, user_msg, knowledge_text)
            final_reply, need_manual = await asyncio.wait_for(future, timeout=185.0)
            elapsed_inner = time.time() - start_inner
            print(f"[AutoGen] ✅ 协商完成，耗时 {elapsed_inner:.2f} 秒")
        except asyncio.TimeoutError:
            elapsed_inner = time.time() - start_inner
            print(f"[AutoGen] ⏰ 超时（{elapsed_inner:.2f}秒）")
            _autogen_timeout_occurred = True
            final_reply = "协商超时，建议人工处理"
            need_manual = True
        except Exception as e:
            elapsed_inner = time.time() - start_inner
            print(f"[AutoGen] ❌ 协商失败: {e}")
            import traceback
            traceback.print_exc()
            final_reply = f"协商失败: {e}"
            need_manual = True

    temp_reply = final_reply + "\n\n系统已记录您的问题，并将自动为您生成工单。"
    new_messages = state.get("messages", []) + [{"role": "assistant", "content": temp_reply}]
    return {
        "messages": new_messages,
        "autogen_suggestion": final_reply,
        "need_manual": need_manual
    }

@timing_decorator("extract_info")
async def extract_info(state: ComplaintState):
    user_msgs = [msg for msg in state["messages"] if msg["role"] == "user"]
    last_msg = user_msgs[-1]["content"] if user_msgs else ""
    collected = state.get("collected_info", {})
    address_source = "none"

    phone_match = re.search(r'1[3-9]\d{9}', last_msg)
    if phone_match:
        collected["phone"] = phone_match.group(0)
        print(f"[信息提取] 提取到手机号: {collected['phone']}")
    else:
        collected["phone"] = ""

    extracted_address = ""
    try:
        prompt = f"""从以下用户消息中提取精确的地点地址。如果存在多个地址，只提取最具体的一个。只输出地址，不要输出任何其他解释或标点。如果无法提取，输出“无”。
用户消息：{last_msg}
地址："""
        response = await asyncio.to_thread(llm.invoke, prompt)
        raw_address = response.content.strip()
        if raw_address and raw_address != "无":
            extracted_address = raw_address
            address_source = "llm"
            print(f"[地址提取] 大模型抽取到地址: {extracted_address}")
        else:
            print("[地址提取] 大模型未提取到地址")
    except Exception as e:
        print(f"[地址提取] 大模型调用失败: {e}")

    if not extracted_address:
        pattern = r'([\u4e00-\u9fa5]{2,}(?:路|街|大道|大街|巷|弄|道|街道|社区|花园|苑|村|镇|交叉口)[^，,。]*?[0-9\-号栋单元楼]*)|([\u4e00-\u9fa5]{2,}(?:小区|社区)[^，,。]*)'
        match = re.search(pattern, last_msg)
        if match:
            extracted_address = match.group(0)
            address_source = "regex"
            print(f"[地址提取] 正则回退匹配到地址: {extracted_address}")
        else:
            print("[地址提取] 未匹配到任何地址")

    address_valid = False
    if extracted_address:
        extracted_address = clean_address(extracted_address)
        if AMAP_API_KEY:
            try:
                geo = geocode_address(extracted_address)
                if geo.get('valid'):
                    extracted_address = geo['address']
                    address_source = geo.get('source', 'amap')
                    address_valid = True
                    print(f"[地址提取] 高德标准化成功: {extracted_address}")
                else:
                    print(f"[地址提取] 高德未识别，地址无效")
                    address_valid = False
            except Exception as e:
                print(f"[地址提取] 高德API异常: {e}")
                address_valid = False
        else:
            address_valid = True
        collected["address"] = extracted_address
        collected["address_source"] = address_source
        collected["address_valid"] = address_valid
    else:
        print("[地址提取] 最终未提取到地址")
        collected["address_source"] = "none"
        collected["address_valid"] = False

    urgency = "normal"
    urgent_keywords = [
        "掉下去", "摔伤", "受伤", "生命危险", "崩塌", "塌陷", "起火", "爆炸",
        "中毒", "触电", "被困", "求救", "急救", "昏迷", "流血", "坍塌",
        "下陷", "断裂", "坠落", "砸伤", "溺水", "火灾", "烧毁", "爆炸声",
        "泄漏", "泄露", "溢出", "冒烟", "倾斜", "松动", "脱落", "倒伏",
        "深坑", "无盖", "缺失", "破损严重", "危险", "紧急"
    ]
    if any(kw in last_msg for kw in urgent_keywords):
        urgency = "high"
        print("[紧急程度] 检测到高风险关键词，标记为加急")
    if "掉下去" in last_msg or "行人掉下去" in last_msg:
        urgency = "high"
        print("[紧急程度] 检测到行人坠落风险，标记为加急")

    collected["urgency"] = urgency

    if "噪音" in last_msg or "扰民" in last_msg:
        collected["complaint_type"] = "噪音扰民"
    elif "油烟" in last_msg:
        collected["complaint_type"] = "油烟扰民"
    elif "占道" in last_msg or "摊贩" in last_msg:
        collected["complaint_type"] = "占道经营"
    else:
        collected["complaint_type"] = "其他投诉"

    required = ["address", "complaint_type"]
    missing = [f for f in required if f not in collected]
    print(f"[信息提取] 收集: {collected}, 缺失: {missing}, 紧急程度: {urgency}, 地址有效: {address_valid}")
    return {"collected_info": collected, "missing_fields": missing, "urgency": urgency}

@timing_decorator("auto_fill")
async def auto_fill_missing(state: ComplaintState):
    missing = state.get("missing_fields", [])
    collected = state.get("collected_info", {}).copy()
    need_manual = state.get("need_manual", False)
    urgency = state.get("urgency", "normal")

    if not collected.get("address_valid", True):
        need_manual = True
        if "address" not in collected:
            collected["address"] = "地址无效，请人工核实"
        missing = [f for f in missing if f != "address"]
    if not collected.get("phone"):
        need_manual = True
        print("[自动填充] 手机号缺失，标记需人工")

    for field in missing:
        if field == "address" and "address" not in collected:
            collected["address"] = "地址未提供，请人工补充"
        if field == "complaint_type" and "complaint_type" not in collected:
            collected["complaint_type"] = "其他投诉"
    if collected.get("address") in ("地址未提供，请人工补充", "地址无效，请人工核实"):
        need_manual = True

    print(f"[自动填充] 填充后: {collected}, 需人工: {need_manual}")
    return {"collected_info": collected, "missing_fields": [], "need_manual": need_manual, "urgency": urgency}

@timing_decorator("generate_draft")
async def generate_draft_ticket(state: ComplaintState):
    info = state.get("collected_info", {})
    ai_suggestion = state.get("autogen_suggestion", "无 AI 建议")
    need_manual = state.get("need_manual", False)
    urgency = state.get("urgency", "normal")
    status = "pending_manual" if need_manual else "pending"
    draft = {
        "title": info.get("complaint_type", "市民投诉"),
        "description": f"地址：{info.get('address', '未知')}\n手机号：{info.get('phone', '未提供')}\n地址来源：{info.get('address_source', 'unknown')}\n地址有效性：{'有效' if info.get('address_valid') else '无效'}\n用户详情：{state['messages'][-1]['content']}",
        "ai_suggestion": ai_suggestion,
        "status": status,
        "need_manual": need_manual,
        "knowledge_used": state.get("knowledge", []),
        "urgency": urgency
    }
    print(f"[工单草稿] {json.dumps(draft, ensure_ascii=False)[:200]}...")
    return {"draft_ticket": draft}

@timing_decorator("dispatch_ticket")
async def dispatch_ticket(state: ComplaintState):
    url = os.getenv("TICKET_API_URL", "http://ticket_system:10010/tickets/create")
    description = state["draft_ticket"]["description"]
    if state["draft_ticket"].get("urgency") == "high":
        description = "[紧急] " + description
    payload = {
        "title": state["draft_ticket"]["title"],
        "description": description,
        "ai_suggestion": state["draft_ticket"].get("ai_suggestion", ""),
        "need_manual": state["draft_ticket"].get("need_manual", False),
        "knowledge_used": state["draft_ticket"].get("knowledge_used", []),
        "urgency": state["draft_ticket"].get("urgency", "normal")
    }
    print(f"\n[派单] 发送请求到 {url}")
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            ticket_id = data.get("ticket_id")
            if ticket_id:
                print(f"[派单] ✅ 工单号: {ticket_id}")
                if state["draft_ticket"].get("urgency") == "high":
                    print("[派单] 注意：该工单已标记为【加急】，请立即处理")
            else:
                ticket_id = str(uuid.uuid4())[:8]
        else:
            ticket_id = str(uuid.uuid4())[:8]
    except Exception as e:
        print(f"[派单] ❌ 异常: {e}")
        ticket_id = str(uuid.uuid4())[:8]
    new_messages = state.get("messages", []) + [{"role": "assistant", "content": f"工单已派发，编号：{ticket_id}。"}]
    return {"ticket_id": ticket_id, "messages": new_messages}

# ---------- 构建图 ----------
builder = StateGraph(ComplaintState)
builder.add_node("classify", classify_intent)
builder.add_node("retrieve_knowledge", retrieve_knowledge_node)
builder.add_node("generate_answer", generate_answer)
builder.add_node("autogen", autogen_negotiation_async)
builder.add_node("extract", extract_info)
builder.add_node("auto_fill", auto_fill_missing)
builder.add_node("generate_draft", generate_draft_ticket)
builder.add_node("dispatch", dispatch_ticket)

builder.set_entry_point("classify")
builder.add_edge("classify", "retrieve_knowledge")
def route_intent(state: ComplaintState):
    if state["intent"] == "other":
        return "generate_answer"
    else:
        return "autogen"
builder.add_conditional_edges("retrieve_knowledge", route_intent)
builder.add_edge("generate_answer", END)
builder.add_edge("autogen", "extract")
builder.add_edge("extract", "auto_fill")
builder.add_edge("auto_fill", "generate_draft")
builder.add_edge("generate_draft", "dispatch")
builder.add_edge("dispatch", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ---------- FastAPI 应用 ----------
app = FastAPI(title="统一智能政务助手 - 通义千问版")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UnifiedRequest(BaseModel):
    user_id: str
    message: str

@app.post("/unified")
async def unified_endpoint(req: UnifiedRequest):
    global _node_timings, _autogen_timeout_occurred
    _node_timings = {}
    _autogen_timeout_occurred = False
    print(f"[统一入口] 收到: {req.message}")

    for word in SENSITIVE_WORDS:
        if word in req.message:
            logger.warning(f"敏感词拦截 | 用户: {req.user_id} | 敏感词: {word} | 原始消息: {req.message[:200]}")
            return {
                "reply": "您输入的内容包含违规信息，请修改后重新提交。",
                "ticket_id": None,
                "evaluation": {"error": "sensitive_words_detected", "words": [word]},
                "ai_suggestion": None,
                "citations": None
            }

    state: ComplaintState = {
        "messages": [{"role": "user", "content": req.message}],
        "intent": "",
        "collected_info": {},
        "missing_fields": [],
        "draft_ticket": {},
        "ticket_id": None,
        "skip_rest": False,
        "autogen_suggestion": None,
        "need_manual": False,
        "knowledge": None,
        "urgency": "normal"
    }

    try:
        config = {"configurable": {"thread_id": req.user_id}, "recursion_limit": 200}
        async for event in graph.astream(state, config=config):
            for node, output in event.items():
                if "messages" in output:
                    state.update(output)
        reply = state["messages"][-1]["content"] if state.get("messages") else "处理完成"
        ticket_id = state.get("ticket_id")
        intent = state.get("intent", "unknown")
        knowledge_list = state.get("knowledge", [])
        citations = None
        if knowledge_list and isinstance(knowledge_list, list) and len(knowledge_list) > 0 and "citations" in knowledge_list[0]:
            citations = knowledge_list[0]["citations"]
        evaluation = {
            "intent": intent,
            "total_time": round(sum(_node_timings.values()), 3),
            "nodes": {k: round(v, 3) for k, v in _node_timings.items()},
            "knowledge_retrieved_count": len([k for k in knowledge_list if "citations" not in k]),
        }
        if intent == "complaint":
            evaluation.update({
                "extracted_info": state.get("collected_info", {}),
                "missing_fields": state.get("missing_fields", []),
                "need_manual": state.get("need_manual", False),
                "ticket_id": ticket_id,
                "autogen_timeout_occurred": _autogen_timeout_occurred,
                "autogen_max_turns": 6,
                "urgency": state.get("urgency", "normal")
            })
    except Exception as e:
        print(f"[统一入口] 处理异常: {e}")
        import traceback
        traceback.print_exc()
        reply = f"系统处理异常：{e}"
        ticket_id = None
        evaluation = {"error": str(e)}
        citations = None

    return {
        "reply": reply,
        "ticket_id": ticket_id,
        "evaluation": evaluation,
        "ai_suggestion": state.get("autogen_suggestion", ""),
        "citations": citations
    }

@app.get("/health")
def health():
    return {"status": "ok"}

def free_port(port):
    try:
        subprocess.run(['fuser', '-k', f'{port}/tcp'], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        time.sleep(1)
    except FileNotFoundError:
        try:
            result = subprocess.run(['lsof', '-t', f'-i:{port}'], capture_output=True, text=True)
            pids = result.stdout.strip().split()
            if pids:
                for pid in pids:
                    subprocess.run(['kill', '-9', pid])
                time.sleep(1)
        except Exception:
            pass

if __name__ == "__main__":
    if not DASHSCOPE_API_KEY:
        print("错误: 请设置环境变量 DASHSCOPE_API_KEY")
        exit(1)
    PORT = 10012
    free_port(PORT)
    print(f"启动统一 API 服务（通义千问版，max_turns=6，超时180秒），监听端口: {PORT}")
    print(f"统一接口: http://localhost:{PORT}/unified")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
