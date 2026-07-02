# config_data.py
import os

# 基础配置
md5_path = "./database/career_md5.text"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")  # 在环境变量中配置 DashScope Key
EMBEDDINGS_MODEL = "text-embedding-v4"

# Milvus 配置 (使用 Milvus Lite 本地文件模式)
MILVUS_URI = "./database/career_milvus_db.db"
COLLECTION_NAME = "career_rag_collection"

# 语义分割配置
BREAKPOINT_TYPE = "percentile"  # 语义断点类型
BUFFER_SIZE = 1                 # 结合上下文句子的数量

# 混合检索与召回配置
BM25_CORPUS_PATH = "./database/career_bm25_corpus.pkl" # 本地持久化 BM25 语料
AGENT_MEMORY_PATH = "./database/career_agent_memory.jsonl" # 兼容旧版 Agent 长期记忆
AGENT_MEMORY_PROFILE_PATH = "./database/career_agent_profile.json" # 结构化候选人画像记忆
SIMILARITY_THRESHOLD = 3        # 最终返回的文档数量 (K)
DENSE_WEIGHT = 0.7              # 语义检索权重
SPARSE_WEIGHT = 0.3             # 关键词检索权重

# 文本限制
MAX_SPLIT_CHAR_NUMBER = 1000

#  API服务
# MySQL (生产环境): "mysql+aiomysql://用户名:密码@localhost:3306/数据库名?charset=utf8"
# SQLite (本地开发):
ASYNC_DATABASE_URL = "sqlite+aiosqlite:///./database/career_chat.db"
SALT_SUFFIX = "CAREER_RAG"
