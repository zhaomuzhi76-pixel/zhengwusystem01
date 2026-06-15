from fastapi import FastAPI, HTTPException, Header, Request
from pydantic import BaseModel
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from typing import List, Optional
import os

app = FastAPI(title="External Knowledge Base for Dify")

CHROMA_PERSIST_DIR = "./chroma_db_policy"
EMBEDDING_MODEL = "qwen3-embedding:latest"   # 改为本地模型
OLLAMA_BASE_URL = "http://ollama:11434"   # 访问宿主机 Ollama
API_KEY = "my-secret-key-for-dify"
PORT = 10011

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)
vectorstore = Chroma(
    persist_directory=CHROMA_PERSIST_DIR,
    embedding_function=embeddings
)

@app.post("/retrieval")
async def retrieval(
    request: Request,
    authorization: Optional[str] = Header(None)
):
    if not authorization or authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    body = await request.json()
    query = body.get("query")
    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' field")
    retrieval_setting = body.get("retrieval_setting", {})
    top_k = retrieval_setting.get("top_k", 3)
    docs = vectorstore.similarity_search(query, k=top_k)
    records = []
    for doc in docs:
        records.append({
            "content": doc.page_content,
            "score": 0.8,
            "title": doc.metadata.get("source", "unknown"),
            "metadata": doc.metadata
        })
    return {"records": records}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
