#!/usr/bin/env python3
"""
完整知识库构建脚本
支持格式：.docx, .pdf, .xlsx, .xls, .csv
数据源目录 ./data/市民热线政务系统
存储路径 ./chroma_db_policy
"""

import os
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ========== 配置 ==========
DATA_DIR = "./data/市民热线政务系统"
CHROMA_PATH = "./chroma_db_policy"
EMBEDDING_MODEL = "qwen3-embedding:latest"
OLLAMA_BASE = "http://localhost:11434"

LOADERS = {
    ".docx": Docx2txtLoader,
    ".pdf": PyPDFLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls": UnstructuredExcelLoader,
    ".csv": CSVLoader,
}

def load_documents():
    docs = []
    for root, dirs, files in os.walk(DATA_DIR):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext not in LOADERS:
                print(f"跳过不支持文件: {file}")
                continue
            file_path = os.path.join(root, file)
            try:
                print(f"正在加载: {file}")
                loader_class = LOADERS[ext]
                if ext in (".xlsx", ".xls"):
                    loader = loader_class(file_path, mode="elements")
                else:
                    loader = loader_class(file_path)
                loaded = loader.load()
                docs.extend(loaded)
                print(f"  成功加载 {len(loaded)} 个片段")
            except Exception as e:
                print(f"加载失败 {file}: {e}")
    return docs

def main():
    print("=" * 50)
    print("开始构建完整知识库")
    print("数据目录:", DATA_DIR)
    print("存储路径:", CHROMA_PATH)
    print("=" * 50)

    print("\n[1/4] 加载文档...")
    docs = load_documents()
    if not docs:
        print("错误：未找到任何文档，请检查路径")
        return
    print(f"共加载原始文档 {len(docs)} 个片段")

    print("\n[2/4] 文本分割...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"切分为 {len(chunks)} 个文本块")

    print("\n[3/4] 初始化嵌入模型...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE)

    print("\n[4/4] 构建/更新向量库...")
    # Chroma 会自动持久化到 persist_directory，无需手动调用 .persist()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print("知识库构建完成，保存在", CHROMA_PATH)

if __name__ == "__main__":
    main()
