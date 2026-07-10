from pydantic import BaseModel
from typing import Optional, List

# 登录请求
class LoginReq(BaseModel):
    username: str
    password: str

# 对话请求
class ChatReq(BaseModel):
    user_id: int
    query: str

# 文件上传响应
class FileResp(BaseModel):
    file_id: int
    file_name: str
    msg: str