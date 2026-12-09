import os
# 设置 Hugging Face 国内镜像，避免联网卡死
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import os
from dotenv import load_dotenv

# 自动寻找当前目录下的 .env 文件，并把它里面的内容加载到系统环境变量中
load_dotenv()

# 用 os.getenv() 读取
api_key = os.getenv("OPENAI_API_KEY")
api_base = os.getenv("OPENAI_API_BASE")

print(f"API Key 读取成功，前几位是: {api_key[:5]}...") # 这行只是测试用的，确认读到了就行
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

os.environ["OPENAI_API_KEY"] = "OPENAI_API_KEY"
os.environ["OPENAI_API_BASE"] = "OPENAI_API_BASE"

# 2. 初始化模型
llm = ChatOpenAI(model="deepseek-chat", temperature=0.1)

# 3. 加载之前建好的向量库
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
if not os.path.exists("./chroma_db"):
    print("未找到数据库，正在重新构建...")
    loader = PyPDFLoader("test.pdf")
    docs = loader.load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
else:
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. 定义 Prompt
system_prompt = (
    "你是一个专业的文档问答助手。"
    "请严格根据下面检索到的上下文来回答问题。"
    "如果找不到答案，请直接说“文档中未提及”，绝对不要编造。\n\n"
    "上下文：\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])


# 5. 定义一个格式化文档的函数
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# 6. 【核心魔法】使用 LCEL 管道符 (|) 组装 RAG 链
# 它的逻辑是：把输入变成字典（上下文和问题） -> 填入Prompt -> 发给大模型 -> 提取纯文本结果
rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
)

# 7. 运行对话
print("✅ AI 已就绪！输入 '退出' 结束对话。")
while True:
    user_input = input("\n你: ")
    if user_input == "退出":
        break
    if not user_input.strip():
        continue

    print("AI 思考中...")
    response = rag_chain.invoke(user_input)
    print(f"AI: {response}")