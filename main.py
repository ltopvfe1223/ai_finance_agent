"""
FastAPI后端主入口文件
提供登录、文档上传、AI财务对话、前端静态页面服务接口
"""
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import os, uuid
from config import UPLOAD_DIR
# 业务数据库、解析、向量库、智能体模块导入
from schemas import LoginReq, ChatReq
from db_mysql import verify_user, insert_file_record, save_chat
from file_parser import parse_file, split_text
from db_milvus import add_text_to_milvus
from agent_core import run_finance_agent

# 初始化FastAPI应用实例
app = FastAPI(title="AI财务智能助手 LangChain1.0新版")

# 挂载前端静态资源目录（dist打包产物存放至static文件夹）
app.mount("/static", StaticFiles(directory="static"), name="static")

# 跨域中间件（开发环境放行全部跨域，生产环境可限制指定域名）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===================== 业务接口区域 =====================
@app.post("/api/login", summary="用户登录接口")
async def login(req: LoginReq):
    """账号密码校验登录，返回用户唯一ID"""
    uid = verify_user(req.username, req.password)
    if not uid:
        raise HTTPException(status_code=401, detail="账号或密码错误")
    return {"code": 200, "msg": "登录成功", "user_id": uid}

@app.post("/api/upload_file", summary="财务文档上传&向量化入库接口")
async def upload_file(
    user_id: str = Form(..., description="登录用户ID"),
    file: UploadFile = File(..., description="上传文档文件")
):
    # 自动创建上传存储目录
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    filename = file.filename
    suffix = filename.split(".")[-1].lower()
    # 限制允许上传的文档格式
    allow_type = ["pdf", "txt", "md", "docx"]
    if suffix not in allow_type:
        raise HTTPException(status_code=400, detail="仅支持 pdf/txt/md/docx，不支持 .doc 老式文档")

    # 生成唯一文件名，防止同名文件覆盖
    unique_name = f"{uuid.uuid4()}.{suffix}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)

    # 二进制写入本地文件
    with open(save_path, "wb") as f:
        f.write(await file.read())

    # 校验文件是否有效
    if not os.path.exists(save_path) or os.path.getsize(save_path) == 0:
        raise HTTPException(status_code=500, detail="文件上传不完整，为空或损坏")

    # 解析文档提取纯文本
    text = parse_file(save_path.replace("\\", "/"), suffix)
    # 文本分片拆分
    chunks = split_text(text)
    # 过滤空白无效分片
    chunks = [c.strip() for c in chunks if c.strip()]
    if not chunks:
        raise HTTPException(status_code=400, detail="文档未识别到有效文字内容")

    # 分片批量写入Milvus向量知识库
    try:
        add_text_to_milvus(chunks)
    except Exception as e:
        # 打印完整错误堆栈，查看Milvus真实报错
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=503, detail=f"向量库入库失败：{str(e)}")

    # 转换用户ID为数字，存入MySQL文件记录
    try:
        uid_int = int(user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="用户ID格式错误")

    # 插入文件上传记录至MySQL
    fid = insert_file_record(filename, suffix, save_path, "finance_knowledge", uid_int)
    return {"code":200, "msg":"文件解析并向量化完成", "file_id":fid}

@app.post("/api/chat", summary="财务AI对话接口")
async def chat(req: ChatReq):
    try:
        # 修复：参数顺序纠正 run_finance_agent(prompt, user_id)
        answer = await run_finance_agent(req.query, req.user_id)
        # save_chat是同步函数，删除await
        save_chat(req.user_id, req.query, answer)
        return {"code":200, "data": {"answer": answer}}
    except HTTPException as he:
        raise he
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"AI对话服务异常：{str(e)}")

# ===================== SPA前端路由兜底处理（解决页面刷新404） =====================
# 静态资源后缀列表，匹配则直接返回静态文件，不跳转首页
static_suffix = (".js", ".css", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".woff", ".woff2", ".ttf", ".map", ".json")

@app.get("/{full_path:path}", summary="前端SPA页面兜底路由")
async def serve_spa(full_path: str):
    index_html_path = os.path.join("static", "index.html")
    target_static_file = os.path.join("static", full_path)

    # 请求为静态资源，文件不存在返回404
    if full_path.endswith(static_suffix):
        if os.path.exists(target_static_file):
            return FileResponse(target_static_file)
        return JSONResponse(status_code=404, content={"msg": "前端静态资源不存在"})

    # 前端页面路由，统一返回index.html由前端路由接管
    return FileResponse(index_html_path)

# 服务启动入口
if __name__ == "__main__":
    import uvicorn
    # 生产环境关闭热重载，提升性能；本地开发可改为 reload=True
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)