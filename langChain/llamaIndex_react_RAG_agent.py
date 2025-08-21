from llama_index.core import (VectorStoreIndex,SimpleDirectoryReader,Settings)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import StorageContext #管理索引数据存储
from llama_index.core.tools import QueryEngineTool#将查询引擎转换为 “可调用工具” 将‘说明书’和查询引擎绑定起来
from llama_index.core.tools import ToolMetadata #描述工具的基本信息
#从本地读取索引
from llama_index.core import load_index_from_storage
from llama_index.llms.deepseek import DeepSeek
from llama_index.core.agent.workflow import ReActAgent  # 新版（推荐）workflow得用异步事件循环
from llama_index.core.memory import ChatMemoryBuffer
import asyncio  # 导入异步模块
from dotenv import load_dotenv
import os

load_dotenv()


llm = DeepSeek(
    model='deepseek-chat',
    api_key=os.getenv('DeepSeek_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL'),
)
#避免默认使用openai的模型，Setting来配置当前的模型
Settings.llm = llm
#词嵌入模型,本地部署的bge-small-zh-v1.5，用于后续的存储和检索3
Settings.embed_model = HuggingFaceEmbedding(
    model_name=os.getenv("HUGGINGFACE_MODEL_NAME"))

# #加载文件1
# A_docs = SimpleDirectoryReader(input_files=["E:/easy_agent/data/电商A-Third Quarter 2023 Results.pdf"]).load_data()
# B_docs = SimpleDirectoryReader(input_files=["E:/easy_agent/data/电商B-Third Quarter 2023 Results.pdf"]).load_data()
# #创建索引，转换2
# A_index = VectorStoreIndex(A_docs)
# B_index = VectorStoreIndex(B_docs)
# #存储文件夹4
# A_index.storage_context.persist(persist_dir='./storage/A')
# B_index.storage_context.persist(persist_dir='./storage/B')

#从本地读取

storage_context = StorageContext.from_defaults(persist_dir='./storage/A')
A_index = load_index_from_storage(storage_context=storage_context)
storage_context = StorageContext.from_defaults(persist_dir='./storage/B')
B_index = load_index_from_storage(storage_context=storage_context)
index_loaded = True

#创建索引引擎
A_engine = A_index.as_query_engine(similar_top_k = 3) #as_query_engine() 封装了底层复杂的 “向量检索”“提示词构建”“LLM 调用” 等逻辑
B_engine = B_index.as_query_engine(similar_top_K = 3)

#配置查询工具
query_engine_tool =[
    QueryEngineTool(
        query_engine=A_engine,
        metadata=ToolMetadata(
            name='A_Finance',
            description='用于提供电商A的财务信息'
        ),
    ),
    QueryEngineTool(
        query_engine=B_engine,
        metadata=ToolMetadata(
            name='B_Finance',
            description='用于提供电商B的财务信息'
        )
    )
]
# 创建内存组件（解决 missing 'memory' 参数问题）
memory = ChatMemoryBuffer.from_defaults(token_limit=2000) #Agent 的核心能力之一是处理多轮对话（比如 “先问 A 的销售额，再问 B 的，最后比较两者”）
# 创建工具列表（确保工具格式正确）
tools = query_engine_tool # 假设 query_engine_tool 是已定义的工具
# 初始化新版 ReActAgent
agent = ReActAgent(
    tools=tools,
    llm=llm,  # 之前定义的 DeepSeek 模型
    memory=memory,
    verbose=True
)
# 定义异步函数执行查询
async def run_agent_query():
    response = await agent.run('比较一下两家电商的销售额,用中文输出')
    print(response)

# 启动异步事件循环
asyncio.run(run_agent_query())

#异步事件循环（Asynchronous Event Loop）是 Python 异步编程的核心组件，负责管理和调度异步任务
# （如网络请求、IO 操作）的执行顺序，实现 “非阻塞” 运行以提升效率。 核心就是 主线不阻塞、支线并行处理
