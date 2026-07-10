"""
文档解析与文本分片工具模块
功能：解析 pdf/docx/txt/md 财务文档，对纯文本做语义分片过滤
配套 Milvus 向量入库使用，分片规则适配财务长文本段落
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import *

# 财务文档专用递归文本分割器
# chunk_size：单片段最大字符长度，chunk_overlap：相邻片段重叠长度，保留上下文语义
# separators：优先按财务文档大分隔线、段落、句号拆分，减少语义断裂
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=80,
    separators=[
        "\n==============================\n",
        "\n\n",
        "\n",
        "。",
        " ",
        ""
    ]
)

def split_text(text: str) -> list[str]:
    """
    对完整文档纯文本进行语义分片，过滤无效过短内容
    :param text: 完整文档提取后的纯文本字符串
    :return: 清洗过滤后的文本分片列表
    """
    # 执行文本分片
    chunks = splitter.split_text(text)
    # 过滤规则：去除空白、仅保留长度大于80的有效财务文本片段
    valid_chunks = [c.strip() for c in chunks if c.strip() and len(c.strip()) > 80]
    return valid_chunks


def parse_file(file_path: str, suffix: str) -> str:
    """
    根据文件后缀解析本地文档，统一输出拼接后的纯文本
    支持格式：docx / pdf / txt / md
    :param file_path: 文件本地完整路径
    :param suffix: 文件后缀小写（pdf/docx/txt/md）
    :return: 去除首尾空白的完整文档文本
    """
    full_text = ""

    # Word文档解析
    if suffix == "docx":
        from docx import Document
        doc = Document(file_path)
        for paragraph in doc.paragraphs:
            full_text += paragraph.text + "\n"

    # PDF文档解析
    elif suffix == "pdf":
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_content = page.extract_text() or ""
            full_text += page_content + "\n"

    # 纯文本、Markdown文档解析
    elif suffix in ("txt", "md"):
        # 忽略编码异常字符，防止特殊财务文档读取崩溃
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            full_text = f.read()

    # 去除首尾空白后返回
    return full_text.strip()