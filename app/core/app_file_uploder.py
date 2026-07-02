"""
基于Streamlit完成WEB网页上传服务

当WEB页面发生变化（刷新 上传）则代码重新执行一遍，因此要用seesion_state
"""
import time
import sys
import os
import io

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from app.core.knowledge_base import KnowledgeBaseService
st.set_page_config(page_title="CareerLens 知识库更新", page_icon="CL", layout="centered")
st.title("CareerLens 求职知识库更新台")
st.caption("上传岗位 JD、简历片段、项目说明或面试题库，系统会写入 Milvus + BM25 混合检索知识库。")


def read_uploaded_text(upload_file):
    suffix = os.path.splitext(upload_file.name.lower())[1]
    content = upload_file.getvalue()

    if suffix in {".txt", ".md"}:
        for encoding in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("文本文件编码无法识别")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("缺少 pypdf 依赖，请先安装 requirements.txt") from exc
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    raise ValueError("仅支持 txt、md、pdf 文件")

# 添加文件上传服务
if 'service' not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

upload_file = st.file_uploader("请上传 txt / md / pdf 求职资料",
                 type=["txt", "md", "pdf"],
                 accept_multiple_files=False)# 仅接受一个文件的上传

if upload_file:
    file_name=upload_file.name
    file_size=upload_file.size/1024
    file_type=upload_file.type
    st.subheader(f"文件名：{file_name}")
    st.write(f"格式：{file_type} ｜大小：{file_size:.2f}KB")
    try:
        text = read_uploaded_text(upload_file)
        with st.spinner("正在切分、向量化并写入求职知识库..."):
            time.sleep(1)
            result = st.session_state["service"].upload_by_str(text, file_name)
            st.success(result)
    except Exception as exc:
        st.error(str(exc))
