import pymysql
from config import *

def get_mysql_conn():
    conn = pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PWD,
        database=MYSQL_DB,
        charset="utf8mb4"
    )
    return conn

# 用户登录校验
def verify_user(username: str, password: str):
    conn = get_mysql_conn()
    cur = conn.cursor()
    cur.execute("SELECT id FROM `user` WHERE username=%s AND password=%s", (username, password))
    res = cur.fetchone()
    cur.close()
    conn.close()
    return res[0] if res else None

# 插入上传文件记录
def insert_file_record(filename, ftype, path, coll, user_id):
    conn = get_mysql_conn()
    cur = conn.cursor()
    sql = """
    INSERT INTO finance_file(file_name, file_type, file_path, vector_collection, upload_user)
    VALUES (%s,%s,%s,%s,%s)
    """
    cur.execute(sql, (filename, ftype, path, coll, user_id))
    conn.commit()
    fid = cur.lastrowid
    cur.close()
    conn.close()
    return fid

# 保存聊天记录
def save_chat(user_id, q, a):
    conn = get_mysql_conn()
    cur = conn.cursor()
    cur.execute("INSERT INTO chat_record(user_id,question,answer) VALUES (%s,%s,%s)", (user_id,q,a))
    conn.commit()
    cur.close()
    conn.close()