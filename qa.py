from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA

# 加载已构建的向量库
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:latest",
    base_url="http://localhost:11434"
)
vectorstore = Chroma(persist_directory="./chroma_db_gov", embedding_function=embeddings)

# 使用 qwen3.5:4b 作为生成模型
llm = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://localhost:11434",
    temperature=0.1,
    top_p=0.9
)

# 创建检索问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    return_source_documents=True
)

print("山东12345智能助手已启动，输入问题开始咨询（输入 exit 退出）")
while True:
    query = input("\n市民：")
    if query.lower() == "exit":
        break
    result = qa_chain.invoke({"query": query})
    print(f"助手：{result['result']}")
    print("\n参考依据：")
    for doc in result['source_documents']:
        print(f"- {doc.metadata.get('source', '未知来源')}")
