import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
import jieba

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from FlagEmbedding import FlagReranker
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. 页面设置
# ==========================================
st.set_page_config(page_title="智能文档问答助手", page_icon="🤖")
st.title("🤖 企业级智能文档问答助手")
st.caption("基于 DeepSeek + 混合检索 + Rerank 精排")

from dotenv import load_dotenv

# 自动寻找当前目录下的 .env 文件，并把它里面的内容加载到系统环境变量中
load_dotenv()

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 用 os.getenv() 读取
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    api_key = st.secrets["OPENAI_API_KEY"]

api_base = os.getenv("OPENAI_API_BASE")

if not api_base:
    api_base = st.secrets.get("OPENAI_API_BASE", "http://api.deepseek.com/v1")

print(f"API Key 读取成功，前几位是: {api_key[:5]}...")  # 这行只是测试



llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0.1,
    api_key=api_key,
    base_url="https://api.deepseek.com/v1",

)


# ==========================================
# 3. 缓存模型和检索器
# ==========================================
@st.cache_resource(show_spinner="正在加载向量模型...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")


@st.cache_resource(show_spinner="正在加载重排序模型...")
def load_reranker():
    return FlagReranker('BAAI/bge-reranker-base', use_fp16=True)


embeddings = load_embeddings()
reranker = load_reranker()

# 侧边栏：文件上传
with st.sidebar:
    st.header("📁 文档管理")
    uploaded_file = st.file_uploader("上传你的 PDF 文件", type="pdf")
    if uploaded_file is not None:
        # 保存上传的文件
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("🚀 开始解析并建立索引"):
            with st.spinner("正在切分文档、构建向量库和BM25..."):
                loader = PyPDFLoader("temp.pdf")
                docs = loader.load()
                chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)

                # 建库
                vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./temp_chroma_db")

                # BM25
                bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=jieba.lcut)
                bm25_retriever.k = 10
                vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
                ensemble_retriever = EnsembleRetriever(retrievers=[bm25_retriever, vector_retriever],
                                                       weights=[0.5, 0.5])

                st.session_state["retriever"] = ensemble_retriever
                st.success("✅ 文档解析完成！可以开始提问了。")

# ==========================================
# 4. 聊天界面
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# 展示历史对话
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 接收用户输入
if prompt := st.chat_input("请输入关于文档的问题..."):
    if "retriever" not in st.session_state:
        st.warning("请先在左侧上传 PDF 并点击解析！")
    else:
        # 显示用户问题
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 调用 RAG 链
        with st.chat_message("assistant"):
            with st.spinner("AI 正在思考..."):
                # 1. 混合检索
                raw_docs = st.session_state["retriever"].invoke(prompt)

                # 2. Rerank 精排
                pairs = [[prompt, doc.page_content] for doc in raw_docs]
                scores = reranker.compute_score(pairs)
                doc_score_pairs = list(zip(raw_docs, scores))
                doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
                final_docs = [pair[0] for pair in doc_score_pairs[:3]]

                context = "\n\n".join(doc.page_content for doc in final_docs)

                # 3. 生成回答
                system_prompt = (
                    "你是一个专业的文档问答助手。请严格根据下面检索到的上下文来回答问题。"
                    "如果找不到答案，请直接说“文档中未提及”，绝对不要编造。\n\n"
                    f"上下文：\n{context}"
                )
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    ("human", "{input}"),
                ])
                rag_chain = prompt_template | llm | StrOutputParser()

                response = rag_chain.invoke({"input": prompt})
                st.markdown(response)

                # 显示引用的来源
                with st.expander("📚 查看参考来源片段"):
                    for i, doc in enumerate(final_docs):
                        st.info(f"片段 {i + 1}: {doc.page_content[:200]}...")

                st.session_state.messages.append({"role": "assistant", "content": response})