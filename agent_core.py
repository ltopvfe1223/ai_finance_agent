"""
财务AI Agent核心模块
基于LangChain create_agent快速构建工具智能体
工具：内部财务知识库检索 + Tavily全网财税搜索
记忆：SQLite持久化多轮对话历史
流式输出回答，支持清空会话、查询历史对话
"""
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessageChunk, AIMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
import asyncio
from dotenv import load_dotenv
from common.logger import logger
from db_milvus import search_milvus
from config import SQLITE_DB_PATH, SQLITE_MEM_DIR

# 加载环境变量
load_dotenv()

# ===================== 工具初始化 =====================
# 全网财税搜索工具
web_search = TavilySearch(
    max_results=5,
    topic="general",
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

# ===================== 大语言模型初始化（阿里云通义千问兼容OpenAI） =====================
model = init_chat_model(
    model="qwen3.7-max",
    model_provider="openai",
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    timeout=30  # 加长超时时间，解决接口超时报错
)

# ===================== 查询扩写工具：优化短问题检索命中率 =====================
def rewrite_query(raw_query: str) -> str:
    """
    将用户简短财务问题扩写为专业完整查询语句，提升向量检索匹配度
    :param raw_query: 用户原始提问
    :return: 扩写后的专业查询文本
    """
    rewrite_prompt = f"""
你是财务问题扩写专家，把简短财务问题扩写成详细专业查询语句，保留全部财务关键词，不要额外解释。
原问题：{raw_query}
仅输出扩写后的完整查询文本。
    """
    resp = model.invoke(rewrite_prompt)
    return resp.content.strip()

# ===================== 内部知识库检索工具 =====================
@tool
def finance_knowledge_retrieve(query: str) -> str:
    """
    查询企业内部财务知识库，包含税务、报表、成本、预算、报销制度文档
    优先使用内部文档内容回答，无匹配再调用Tavily搜索外网财税政策
    :param query: 用户财务问题
    """
    try:
        # expand_q = rewrite_query(query)
        return search_milvus(query, top_k=6)
    except Exception as err:
        logger.error(f"知识库检索失败：{str(err)}")
        return "【内部财务向量库未启动，无法调取公司文档，仅使用通用财税知识回答】"

# ===================== 对话记忆持久化SQLite初始化 =====================
# 开启多线程兼容，FastAPI异步多请求不锁库
connection = sqlite3.connect(SQLITE_DB_PATH, check_same_thread=False)
# 初始化记忆存储实例
checkpointer = SqliteSaver(connection)
# 自动创建会话数据表
checkpointer.setup()

# ===================== Agent系统提示词（强约束减少工具循环） =====================
system_prompt = """
你是企业财务专属助手，严格遵守规则：
1. 先调用一次内部财务知识库查询，获取公司制度后优先使用文档内容回答；
2. 仅当知识库完全无相关内容时，最多调用1次Tavily搜索通用财税政策；
3. 全程最多只能进行一轮工具调用，禁止反复循环调用工具；
4. 有内部文档内容就以内部文档为主，不要额外联网；
5. 禁止无意义重复检索知识库、重复搜索；
6. 回答完成后直接输出答案，不再发起新工具调用。
"""

# ===================== 创建智能体 =====================
agent = create_agent(
    model=model,
    tools=[web_search, finance_knowledge_retrieve],
    system_prompt=system_prompt,
    checkpointer=checkpointer
)

# ===================== 流式对话入口（异步接口适配） =====================
async def run_finance_agent(prompt: str, user_id: int) -> str:
    """
    调用财务智能体，收集全部流式输出，拼接成完整文本返回
    :param prompt: 用户提问文本
    :param user_id: 当前登录用户ID，用于区分会话记忆
    :return: 完整回答字符串
    """
    logger.info(f"[用户提问] user_id={user_id} question={prompt}, thread_id=user_{user_id}")
    try:
        # 强制转字符串，兜底防止类型异常
        prompt_str = str(prompt).strip()
        message = HumanMessage(content=prompt_str)
        thread_config = {"configurable": {"thread_id": f"user_{user_id}"}}
        input_msg = {"messages": [message]}

        # 同步agent.stream放入线程池执行
        def sync_stream_generator():
            full_text = ""
            for chunk, metadata in agent.stream(
                input_msg,
                thread_config,
                stream_mode="messages"
            ):
                if isinstance(chunk, AIMessageChunk) and chunk.content.strip():
                    full_text += chunk.content
            return full_text

        # 拿到完整回答字符串
        full_answer = await asyncio.to_thread(sync_stream_generator)
        return full_answer

    except Exception as e:
        logger.error(f"Agent运行异常: {str(e)}", exc_info=True)
        return "信息检索失败，请稍后重新提问。"

# ===================== 会话管理工具 =====================
def clear_messages(user_id: int):
    """
    清空指定用户全部历史对话记忆
    :param user_id: 用户ID
    """
    thread_id = f"user_{user_id}"
    logger.info(f"清空会话历史 thread_id={thread_id}")
    checkpointer.delete_thread(thread_id)

def get_messages(user_id: int) -> list[dict[str, str]]:
    """
    查询用户全部历史对话，转换前端可识别格式
    :param user_id: 用户ID
    :return: 列表 [{role: user/assistant, content: 文本}]
    """
    thread_config = {"configurable": {"thread_id": f"user_{user_id}"}}
    checkpoint = checkpointer.get(thread_config)

    # 无会话记录直接返回空列表
    if not checkpoint:
        return []

    channel_values = checkpoint.get("channel_values", {})
    msg_list = channel_values.get("messages", [])
    result = []

    # 转换消息角色格式
    for msg in msg_list:
        if not msg.content.strip():
            continue
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
    return result