import asyncio
from typing import TypedDict, Annotated
from operator import add

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.config import get_stream_writer
from langgraph.graph import StateGraph
from langgraph.constants import START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os
from pydantic import BaseModel

# #第一种生成对联方法（RAG）：根据对联文档生成向量库（大脑）其中使用了嵌入模型，这样就生成了有索引的向量库，最后用大模型进行输出（找到类似的对联，根据上述对联生成类似的输出）
# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import Chroma  # 这里以 Chroma 向量数据库为例，也可换其他

#第二种方法
from transformers import AutoModelForCausalLM, AutoTokenizer



load_dotenv()

llm = ChatDeepSeek(model='deepseek-chat', base_url=os.getenv("DEEPSEEK_BASE_URL"),
                   api_key=os.getenv("DeepSeek_API_KEY"))

nodes_type = ['other', 'travel', 'joke', 'couple', 'supervisor']


class State(TypedDict):
    """
    State类是一个类型字典，用于定义状态的结构。
    它使用了Python的TypedDict来指定字典中每个键的类型，
    并通过Annotated添加额外的元数据。
    """
    messages: Annotated[list[AnyMessage], add]
    type: str


async def other_node(state: State):
    print('>>> other_node')
    writer = get_stream_writer()
    writer({'node': ">>>> other_node"})
    return {'messages': [HumanMessage(content='我无法回答此问题')], 'type': 'other'}


class InputModel(BaseModel):
    messages: list[AnyMessage]


async def travel_node(state: State):
    print('>>> travel_node')
    writer = get_stream_writer()
    writer({'node': ">>>> travel_node"})

    client = MultiServerMCPClient(
        {
            "mcpServers": {
                "url": "https://mcp.amap.com/mcp?key=f40779249f20c1c194b9c42e01975626",
                "transport": "streamable_http"
            }
        }
    )

    prompt = '你是一个专业的旅游路线规划助手，请根据用户需求，给出一个合理的旅游路线规划方案'
    prompts = [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': state['messages'][0]}
    ]

    tools = await client.get_tools()
    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    input_data = InputModel(
        messages=[HumanMessage(content=state['messages'][0])]
    )
    response = await agent.ainvoke(input_data)

    return {'messages': [AIMessage(content=response['messages'][-1].content)], 'type': 'travel'}


async def joke_node(state: State):
    print('>>> joke_node')
    writer = get_stream_writer()
    writer({'node': ">>>> joke_node"})
    prompt = "你是一个讲笑话的助手，请根据用户需求，讲一个好笑的笑话吧"

    joke = await llm.ainvoke([
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': state['messages'][0].content}
    ])

    return {'messages': [AIMessage(joke.content)], 'type': 'joke'}


async def couple_node(state: State):
    print('>>> couple_node')
    writer = get_stream_writer()
    writer({'node': ">>>> couple_node"})
    agent = create_react_agent(
        model=llm,
        tools={}
    )
    input_data = InputModel(
        messages=[HumanMessage(content=state['messages'][0]),
                  SystemMessage(content='你是提取对联的助手，用户输入上联“五湖四海皆春色”,仅返回:五湖四海皆春色')
                  ]
    )

    response = await agent.ainvoke(input_data)

    model_path = "./resource/couplet-gpt2"
    # 加载分词器（AutoTokenizer 会自动识别模型所需的分词器配置）
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # 加载模型（AutoModelForCausalLM 适配文本生成任务）
    model = AutoModelForCausalLM.from_pretrained(model_path)
    # 1. 文本编码：转成模型可理解的 token ID
    inputs = tokenizer(response['messages'][-1].content, return_tensors="pt")  # pt 表示 PyTorch 张量
    # 2. 模型推理：生成下联（max_new_tokens 控制生成长度，可按需调整）
    outputs = model.generate(
        **inputs,
        max_new_tokens=32,  # 下联长度，对联一般 5/7 字，32 token 足够
        num_beams=3,  # beam search 提升生成质量
        no_repeat_ngram_size=2  # 避免重复短语
    )
    # 3. 解码输出：转成人类可读的文本
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    writer({'agent结果':result})

    return {'messages': [AIMessage(content=result)], 'type': 'couple'}


async def supervisor_node(state: State):
    print('>>> supervisor_node')
    writer = get_stream_writer()
    writer({'node': ">>>> supervisor_node"})
    prompt = """
        "你是一个专业的客服助手，负责对用户的问题进行分类，并将任务分给其他Agent执行。
        如果用户的问题是和旅游路线规划相关的，那就返回travel
        如果用户的问题是希望讲一个笑话，那就返回joke
        如果用户的问题是希望对一个对联，那就返回couple。
        如果是其他的问题，返回 other
        除了这几个选项外，不要返回任何其他的内容
    """
    prompts = [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': state['messages'][0]}
    ]

    if 'type' in state:
        writer({"supervisor_step": f'已经获得{state["type"]}，智能体处理结果'})
        return {'type': END}
    else:
        response = await llm.ainvoke(prompts)
        ResType = response.content
        writer({"supervisor_step": f'问题分类结果为{ResType}'})
        if ResType in nodes_type:
            return {'type': ResType}
        else:
            raise ValueError('Invalid response type: {}'.format(ResType))

    return {'messages': [HumanMessage(content='supervisor_node')], 'type': 'supervisor'}


def routing_func(state: State):
    if state['type'] == 'travel':
        return 'travel_node'
    elif state['type'] == 'joke':
        return 'joke_node'
    elif state['type'] == 'couple':
        return 'couple_node'
    elif state['type'] == END:
        return END
    else:
        return 'other_node'

# # 初始化本地 bge - small - zh - v1.5 向量嵌入模型
# embeddings = HuggingFaceEmbeddings(model_name=os.getenv('HUGGINGFACE_MODEL_NAME'))  # 替换为实际本地模型路径
# # 初始化向量数据库
# # 若还未构建，需先准备对联文本数据并向量化存入，可参考 langchain 文档操作
# vector_store = Chroma(embedding_function=embeddings, persist_directory="path/to/chroma_db")  # 替换为实际向量数据库路径

async def main():
    builder = StateGraph(State)
    builder.add_node('supervisor_node', supervisor_node)
    builder.add_node('travel_node', travel_node)
    builder.add_node('other_node', other_node)
    builder.add_node('joke_node', joke_node)
    builder.add_node('couple_node', couple_node)

    builder.add_edge(START, 'supervisor_node')
    builder.add_conditional_edges('supervisor_node', routing_func,
                                  path_map=['travel_node', 'joke_node', 'couple_node', 'other_node', END])
    builder.add_edge('other_node', 'supervisor_node')
    builder.add_edge('travel_node', 'supervisor_node')
    builder.add_edge('joke_node', 'supervisor_node')
    builder.add_edge('couple_node', 'supervisor_node')

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    config = {
        "configurable": {
            "thread_id": "1"
        }
    }
    async for chunk in graph.astream({'messages': ['帮我对对联，上联是：瑞雪兆丰年']}, config, stream_mode='custom'):
        print(chunk)


if __name__ == '__main__':
    asyncio.run(main())
