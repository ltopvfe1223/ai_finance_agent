"""
Milvus向量库操作模块
功能：集合自动创建、批量文档向量化、财务知识库检索
适配阿里云通义千问Embedding模型
"""
from pymilvus.client.types import MetricType
from pymilvus import MilvusClient
from langchain.embeddings import init_embeddings
from dotenv import load_dotenv
import re
import logging
from config import *

# 加载环境变量（覆盖已有环境变量）
load_dotenv(override=True)

# 全局日志实例
logger = logging.getLogger("milvus_vector")

# ===================== Milvus客户端初始化 =====================
# 初始化Milvus连接客户端
client = MilvusClient(MILVUS_URI)

# 自动创建业务数据库，不存在则新建
existed_databases = client.list_databases()
if DB_NAME not in existed_databases:
    client.create_database(db_name=DB_NAME)
    logger.info(f"Milvus数据库 {DB_NAME} 创建完成")

# 切换至业务数据库
client.use_database(db_name=DB_NAME)

# 重建集合：存在先删除，避免字段/维度冲突
if client.has_collection(collection_name=COLLECTION_NAME):
    client.drop_collection(collection_name=COLLECTION_NAME)
    logger.info(f"旧集合 {COLLECTION_NAME} 已删除，准备重建")

# 创建向量集合，指定向量维度与相似度算法
client.create_collection(
    collection_name=COLLECTION_NAME,
    dimension=EMBED_DIM,
    metric_type="COSINE",  # 文本语义匹配推荐余弦相似度
)

# 创建向量索引，加速检索
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    index_type="AUTOINDEX",
    metric_type="COSINE"
)
client.create_index(
    collection_name=COLLECTION_NAME,
    index_params=index_params
)
logger.info("Milvus集合与向量索引创建完成")

# ===================== 初始化阿里云通义嵌入模型 =====================
embed_model = init_embeddings(
    model="openai:" + EMBED_MODEL_NAME,
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
    check_embedding_ctx_length=False,
)

# ===================== 工具函数 =====================
def clean_embedding_text(raw: str) -> str:
    """
    文本清洗工具：去除多余换行、空格、制表符
    :param raw: 原始文档文本
    :return: 清洗后单行标准文本
    """
    return re.sub(r'\s+', ' ', raw.strip())

# ===================== 入库核心函数 =====================
def add_text_to_milvus(chunks: list):
    """
    批量文档分片写入Milvus向量库
    :param chunks: 文档拆分后的文本分片列表
    """
    # 1. 过滤空文本，清洗有效内容
    text_list = []
    valid_chunks = []
    for chunk in chunks:
        raw_content = chunk
        raw_str = str(raw_content) if raw_content is not None else ""
        clean_str = clean_embedding_text(raw_str)
        if clean_str:
            text_list.append(clean_str)
            valid_chunks.append(chunk)

    # 无有效文本直接终止
    if not text_list:
        logger.warning("无有效清洗文本，跳过Milvus入库")
        return

    # 2. 分批向量化，控制单次接口请求数量
    all_vectors = []
    for start_idx in range(0, len(text_list), BATCH_LIMIT):
        end_idx = start_idx + BATCH_LIMIT
        batch_texts = text_list[start_idx:end_idx]
        logger.info(f"正在向量化批次 {start_idx} ~ {end_idx - 1}，条数：{len(batch_texts)}")
        batch_vectors = embed_model.embed_documents(batch_texts)

        # 强制校验向量维度，防止模型配置不匹配入库报错
        vec_len = len(batch_vectors[0]) if batch_vectors else 0
        if vec_len != EMBED_DIM:
            raise ValueError(f"向量维度异常，预期{EMBED_DIM}，实际{vec_len}")
        all_vectors.extend(batch_vectors)

    logger.info(f"总向量数量：{len(all_vectors)}，有效分片数：{len(valid_chunks)}")

    # 3. 组装Milvus插入数据结构
    insert_data = []
    for idx, chunk in enumerate(valid_chunks):
        insert_data.append({
            "id": idx,
            "vector": all_vectors[idx],
            "text": chunk,
            "source": KNOWLEDGE_FILE,
            "chunk_id": idx
        })

    # 4. 批量插入向量库
    insert_res = client.insert(
        collection_name=COLLECTION_NAME,
        data=insert_data,
    )
    insert_count = insert_res.get("insert_count", 0)
    logger.info(f"Milvus插入成功，入库总条数：{insert_count}")

    # 5. 校验入库数据数量，验证写入成功
    total = client.query(
        collection_name=COLLECTION_NAME,
        filter="id >= 0",
        output_fields=["id"]
    )
    logger.info(f"集合内实际存储数据条数：{len(total)}")

# ===================== 底层检索函数 =====================
def retrieve(query: str, limit: int = 3):
    """
    底层向量相似度检索
    :param query: 用户原始查询问题
    :param limit: 返回匹配片段数量
    :return: Milvus原始匹配结果列表
    """
    # 问题文本向量化
    query_vector = embed_model.embed_query(str(query))
    # 执行向量相似度搜索
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        limit=limit,
        output_fields=["text", "chunk_id", "source"]
    )
    return results[0]

# ===================== 对外提供RAG检索接口 =====================
def search_milvus(query: str, top_k=6) -> str:
    """
    对外提供的财务知识库检索函数
    格式化检索结果，拼接成LLM可直接使用的上下文文本
    :param query: 用户原始问题
    :param top_k: 最大返回匹配片段数量
    :return: 拼接好的知识库上下文字符串
    """
    # 执行向量检索
    hits = retrieve(query, limit=top_k)

    context_blocks = []
    has_valid = False
    logger.info(f"===== 知识库检索查询：{query} =====")
    for i, hit in enumerate(hits, 1):
        text = hit["entity"]["text"]
        source = hit["entity"].get("source", "unknown")
        chunk_id = hit["entity"].get("chunk_id", "unknown")
        score = hit["distance"]  # COSINE算法距离，越接近1相似度越高
        has_valid = True
        logger.info(f"[匹配片段{i}] chunk_id={chunk_id} 相似度={score:.4f} source={source}")
        logger.info(f"片段内容：{text}\n")

        # 标准化上下文片段格式，携带元数据方便溯源
        context_blocks.append(
            f"[片段{i} | chunk_id={chunk_id} | 文档来源={source}]\n{text}"
        )

    # 拼接所有匹配片段
    context = "\n\n".join(context_blocks)
    # 组装给LLM的完整上下文Prompt
    user_prompt = f"""用户问题：{query}
内部财务知识库参考上下文：
{context}
"""
    # 无匹配文档时返回提示文本
    if not has_valid:
        user_prompt = "未匹配到相关内部财务文档，将使用通用财税知识回答。"
    return user_prompt