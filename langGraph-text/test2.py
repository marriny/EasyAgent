from langgraph.checkpoint.memory import InMemorySaver #从 LangGraph 库中导入内存中的检查点存储工具的语句

from langmem.short_term import SummarizationNode #摘要节点  langmem 代理内存管理：短期和长期

#count_tokens_approximately近似估算消息 tokens 数量,trim_messages指定策略修剪对话历史
from langchain_core.messages.utils import count_tokens_approximately,trim_messages

from langgraph.prebuilt.chat_agent_executor import AgentState

# 标准导入方式
from langchain_core.messages import BaseMessage

from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv()


llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.environ.get('DeepSeek_API_KEY'),
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    temperature=0)

#这个是摘要
summarization_node = SummarizationNode(
    token_counter=count_tokens_approximately,
    model=llm,
    max_tokens=360,#当token_counter达到了这个数量就进行一次总结
    max_summary_tokens=128,#总结出的token数量不能超过这个数
    output_messages_key="llm_input_messages",#“模型输出的消息” 应映射到哪个数据字段
)

#这个是裁剪
def pre_model_hook(state):
    trimmed_messages = trim_messages(
        state["messages"],
        strategy="last",#只保留最近的消息
        token_counter=count_tokens_approximately,
        max_tokens=384,#修剪后的消息总 Token 不超过 384；
        start_on="human",
        end_on=("human", "tool"),#定义修剪的起止边界
    )
    return {"llm_input_messages": trimmed_messages}

class State(AgentState):
    # 用于跟踪之前的摘要信息
    # 确保不会在每次调用大语言模型（LLM）时都进行摘要处理
    context: dict[str, Any]#通过保存上下文信息可以避免重复计算，提高效率
    llm_input_messages :  list[BaseMessage] #AgentState中默认添加了这个

@tool
def get_weather(city:str) ->str:
    """获取当日天气情况"""
    if city =='重庆':
        return f'{city}今天天气很好'
    else:
        return f'{city}今天天气很差'

checkpointer = InMemorySaver()

agent = create_react_agent(
    model=llm,
    tools=[get_weather],
    pre_model_hook=summarization_node,
    state_schema=State,
    checkpointer=checkpointer
)

config = {"configurable":
              {"thread_id": "1"}
          }

class InputModel(BaseModel):        #定义输出模型
    messages: list[HumanMessage]

input_data = InputModel(
    messages=[HumanMessage('重庆天气怎么样？')]
)
result = agent.invoke(input_data,config)
print(result)

# class CustomState(AgentState):
#     user_name: str
#
# agent = create_react_agent(
#     # Other agent parameters...
#     state_schema=CustomState,
#     tools=[],
#     model=llm
# )
#
# result = agent.invoke({
#     "messages": "hi!",
#     "user_name": "Jane"
# })
# print(result['messages'][-1].content)



# for chunk in agent.stream(
#     input_data,
#     stream_mode='messages',
#     config=config
# ):
#     print(chunk)
#     print('\n')

# 第二轮对话：查询北京天气
input_data = InputModel(
    messages=[HumanMessage('那北京呢?')]
)
result = agent.invoke(input_data, config)

# 第二轮对话后的状态打印（修正后）
print("第二轮回答：", result)

