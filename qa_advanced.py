import os
import os
from dotenv import load_dotenv

# 自动寻找当前目录下的 .env 文件，并把它里面的内容加载到系统环境变量中
load_dotenv()

# 用 os.getenv() 读取
api_key = os.getenv("OPENAI_API_KEY")
api_base = os.getenv("OPENAI_API_BASE")

print(f"API Key 读取成功，前几位是: {api_key[:5]}...") # 这行只是测试
import jieba
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from FlagEmbedding import FlagReranker

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
load_dotenv()

llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0.1,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)


def build_or_load_knowledge_base(pdf_path: str):
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    if not os.path.exists("./chroma_db"):
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        ).split_documents(docs)
        Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
    else:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        ).split_documents(docs)

    bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=jieba.lcut)
    bm25_retriever.k = 10

    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )


def rerank_documents(query: str, docs: list, reranker: FlagReranker, top_n: int = 3):
    if not docs:
        return []
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.compute_score(pairs)
    doc_score_pairs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [pair[0] for pair in doc_score_pairs[:top_n]]


def main():
    print("Initializing models...")
    ensemble_retriever = build_or_load_knowledge_base("test.pdf")
    reranker = FlagReranker('BAAI/bge-reranker-base', use_fp16=True)

    prompt_template = ChatPromptTemplate.from_messages([
        ("system",
         "你是一个文档问答助手。请严格基于以下上下文回答，未提及的信息请直接回复'文档未提及'。\n\n上下文：\n{context}"),
        ("human", "{input}")
    ])

    rag_chain = prompt_template | llm | StrOutputParser()

    print("System ready. Type 'exit' to quit.\n")
    while True:
        query = input("Query: ")
        if query.lower() in ['exit', 'quit']:
            break
        if not query.strip():
            continue

        raw_docs = ensemble_retriever.invoke(query)
        final_docs = rerank_documents(query, raw_docs, reranker)
        context = "\n\n".join([doc.page_content for doc in final_docs])

        response = rag_chain.invoke({"input": query, "context": context})
        print(f"Answer: {response}\n")


if __name__ == "__main__":
    main()