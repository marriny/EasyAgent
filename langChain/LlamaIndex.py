import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from llama_index.core import (VectorStoreIndex,SimpleDirectoryReader,Settings)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
#导入环境变量
load_dotenv()

#导入pdf文件
documents = SimpleDirectoryReader('data').load_data()

Settings.embed_model = HuggingFaceEmbedding(
    model_name=os.getenv("HUGGINGFACE_MODEL_NAME"),
)

#为文档建立索引
index = VectorStoreIndex.from_documents(documents)


DEEPSEEK_MODEL = "deepseek-chat"
model = ChatOpenAI(
    model=DEEPSEEK_MODEL,
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0
)



Settings.llm =model

#创建查询引擎
query_engine = index.as_query_engine()

# response = query_engine.query("这个学生的名字是？")
# print(response)
# response = query_engine.query('他的指导老师是谁？')
# print(response)
response = query_engine.query('总结一下,用中文输出')
print(response)


#note
#在完成该基于 LlamaIndex 和 DeepSeek 大模型的 PDF 文档问答项目过程中，主要遇到并解决了以下问题，现总结如下：
# 1. 文档加载路径问题
# 问题：使用SimpleDirectoryReader时传入文件路径（如data.pdf），导致报错 “Directory does not exist”。
# 解决：SimpleDirectoryReader需接收目录路径，因此创建data文件夹并将 PDF 文件放入其中，通过SimpleDirectoryReader('data')加载文档。
# 2. 嵌入模型配置问题
# 问题 1：LlamaIndex 默认使用 OpenAI 的text-embedding-ada-002嵌入模型，因缺少 API 密钥报错 “No API key found for OpenAI”。
# 解决 1：改用本地嵌入模型（如BAAI/bge-small-zh-v1.5），通过HuggingFaceEmbedding配置，并安装依赖llama-index-embeddings-huggingface transformers torch。
# 问题 2：加载本地模型时提示 “No sentence-transformers model found”。
# 说明：该提示为正常现象，因BAAI/bge-small-zh-v1.5是原始 HuggingFace 模型，代码会自动创建适配的句子嵌入器（均值池化），不影响功能。
# 问题 3：网络问题导致无法下载模型，报错 “Connection to huggingface.co timed out”。
# 解决：手动下载模型到本地，通过model_name指定本地路径（如C:/Users/Administrator/.cache/modelscope/hub/models/BAAI/bge-small-zh-v1.5）加载。
# 3. 大模型配置与依赖问题
# 问题 1：配置 DeepSeek 大模型后，因缺少桥接依赖，报错 “ModuleNotFoundError: No module named 'llama_index.llms.langchain'”。
# 解决 1：安装llama-index-llms-langchain包，实现 LlamaIndex 与 LangChain 的ChatOpenAI交互。
# 问题 2：调用 DeepSeek 模型时因网络超时报错 “openai.APITimeoutError: Request timed out”。
# 解决 2：检查DeepSeek_API_KEY和base_url正确性，设置网络代理（如HTTP_PROXY），或延长超时时间（timeout=60）。
# 4. 配置顺序与生效问题
# 问题：嵌入模型或大模型配置未在创建索引前生效，导致默认配置覆盖自定义设置。
# 解决：严格按顺序配置：先设置嵌入模型（Settings.embed_model），再加载文档和创建索引，最后配置大模型（Settings.llm）。
# 最终实现
# 通过正确配置本地嵌入模型、解决网络与依赖问题，成功搭建了基于 DeepSeek 大模型的 PDF 问答系统，实现了对文档内容的查询功能（如查询作者、指导老师等信息）。
# 核心是确保嵌入模型和大模型的配置正确、顺序合理，且网络环境支持模型调用或本地加载。