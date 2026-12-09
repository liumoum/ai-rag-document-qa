企业级智能文档问答系统 (RAG + DeepSeek)

本项目是一个基于大语言模型（LLM）的文档问答系统，支持用户上传 PDF 文件并基于文档内容进行精准问答。

核心特性
基础 RAG 架构：基于 LangChain 与 ChromaDB，实现文档解析与向量检索 (`qa.py`)。
进阶混合检索：针对向量检索对专有名词不敏感的痛点，引入 `jieba` 分词与 BM25 算法，配合 `bge-reranker` 进行二次精排 (`qa_advanced.py`)。
Web 交互：基于 Streamlit 构建前端界面，支持多轮对话与参考来源溯源 (`app.py`)。

技术栈
LLM: DeepSeek API
框架: LangChain (LCEL)
向量模型: BAAI/bge-small-zh-v1.5
重排模型: BAAI/bge-reranker-base
前端: Streamlit

运行指南
1. 安装依赖：`pip install -r requirements.txt`
2. 在根目录新建 `.env` 文件，填入以下两行内容：
   ```text
   OPENAI_API_KEY=你的DeepSeek_Key
   OPENAI_API_BASE=https://api.deepseek.com/v1
3. 运行终端程序：`python qa_advanced.py`
4. 运行 Web 版：`streamlit run app.py`

项目结构

```text
├── app.py                 # Web 交互界面 (Streamlit)
├── qa.py                  # 基础 RAG 实现
├── qa_advanced.py         # 进阶版：BM25 混合检索 + Rerank 重排
├── requirements.txt       # 项目依赖清单
├── .gitignore             # Git 忽略配置
└── README.md              # 项目说明
