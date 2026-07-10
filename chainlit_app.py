"""
Chainlit 财务智能助手前端
复用原有 agent_core、db_milvus、config 全部逻辑
自动展示工具调用、流式输出、多轮会话记忆
"""
import chainlit as cl
import asyncio
from agent_core import run_finance_agent, clear_messages, get_messages
from common.logger import logger

# 固定用户ID演示，如需多用户登录可拓展登录面板
FIX_USER_ID = 1

# 会话启动钩子，加载历史对话
@cl.on_chat_start
async def on_chat_start():
    # 读取历史会话
    history = get_messages(FIX_USER_ID)
    for msg in history:
        if msg["role"] == "user":
            await cl.Message(content=msg["content"], author="用户").send()
        else:
            await cl.Message(content=msg["content"], author="财务助手").send()

    await cl.Message(content="你好，我是企业财务智能助手，可以查询内部财务制度、财税政策，有什么财务问题想问我？").send()

# 接收用户提问主逻辑
@cl.on_message
async def main(message: cl.Message):
    user_input = message.content.strip()
    if not user_input:
        return

    # 清空会话指令
    if user_input == "/clear":
        clear_messages(FIX_USER_ID)
        await cl.Message(content="已清空当前会话历史").send()
        return

    # 流式调用你的财务Agent
    full_answer = await run_finance_agent(user_input, FIX_USER_ID)

    # 输出完整回答
    await cl.Message(content=full_answer, author="财务助手").send()

# 可选：侧边栏按钮清空会话
@cl.action_callback("clear_history")
async def on_clear(action):
    clear_messages(FIX_USER_ID)
    await cl.Message(content="会话历史已清空！").send()

# 侧边栏配置
@cl.on_chat_start
async def setup_sidebar():
    actions = [
        cl.Action(name="clear_history", value="clear", label="清空会话历史", description="删除当前全部对话记忆")
    ]
    await cl.ActionBar(actions=actions).send()

# 文件上传处理
@cl.on_file_upload
async def handle_upload(files: list[cl.UploadFile]):
    from file_parser import parse_file, split_text
    from db_milvus import add_text_to_milvus

    for file in files:
        # 读取临时文件路径
        temp_path = file.path
        filename = file.name
        suffix = filename.split(".")[-1].lower()
        try:
            text = parse_file(temp_path, suffix)
            chunks = split_text(text)
            chunks = [c.strip() for c in chunks if c.strip()]
            add_text_to_milvus(chunks)
            await cl.Message(content=f"✅ 文件 {filename} 解析并入库完成！").send()
        except Exception as e:
            err_msg = str(e)
            if "rate limit" in err_msg:
                await cl.Message(content=f"❌ {filename} 上传失败：向量接口限流，请稍后重试").send()
            else:
                await cl.Message(content=f"❌ {filename} 处理失败：{err_msg}").send()