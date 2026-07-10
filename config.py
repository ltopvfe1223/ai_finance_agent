"""
全局配置文件
存放Milvus、MySQL、文件上传、向量模型全局常量
"""
import os

# ===================== MySQL数据库配置 =====================
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PWD = "123456"
MYSQL_DB = "ai_finance_db"

# ===================== Milvus向量库配置 =====================
# Milvus服务连接地址
MILVUS_URI = "http://127.0.0.1:19530"
# Milvus数据库名
DB_NAME = "ai_finance_db"
# 向量集合名称（财务知识库表）
COLLECTION_NAME = "finance_knowledge"
# 初始知识库文本文件路径
KNOWLEDGE_FILE = "./asset/load/knowledge.txt"

# 向量嵌入模型配置 通义千问text-embedding-v4
EMBED_MODEL_NAME = "text-embedding-v4"
# 向量输出维度
EMBED_DIM = 1024
# 批量向量化单次最大条数，控制接口压力
BATCH_LIMIT = 10

# ===================== 文件上传配置 =====================
UPLOAD_DIR = "./upload_files"
# 程序启动自动创建上传目录，避免文件写入报错
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ===================== 会话记忆SQLite目录 =====================
SQLITE_MEM_DIR = "./agent_memory"
os.makedirs(SQLITE_MEM_DIR, exist_ok=True)
SQLITE_DB_PATH = os.path.join(SQLITE_MEM_DIR, "ai_finance_agent.db")