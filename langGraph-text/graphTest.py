from typing import TypedDict,NotRequired
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START,END
from langgraph.graph import StateGraph
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
import os

import uuid


load_dotenv()

llm = ChatDeepSeek(api_key=os.getenv("DeepSeek_API_KEY"),base_url=os.getenv("DEEPSEEK_BASE_URL"), model="deepseek-chat")



# 定义一个名为 State 的 TypedDict 类，用于表示状态字典
class State(TypedDict):
    # author 键是可选的，其值为字符串类型
    author: NotRequired[str]
    # joke 键是可选的，其值为字符串类型
    joke: NotRequired[str]

def author_node(state: State):
    prompt = "请提供一名出名的作者，只需要名字即可"
    auther = llm.invoke(prompt)
    return {"author": auther}
def joke_node(state: State):
    prompt = f"请编写一个关于{state['author']}风格的笑话"
    joke = llm.invoke(prompt)
    return {"joke": joke}

# 创建一个状态图对象
builder = StateGraph(State)
# 显式指定节点名称（字符串）
builder.add_node("author_node", author_node)
builder.add_node("joke_node", joke_node)

builder.add_edge(START, "author_node")
builder.add_edge("author_node", 'joke_node')
builder.add_edge("joke_node", END)

checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)

config = {
    'configurable': {
        'thread_id':uuid.uuid4(), # 每次运行生成一个唯一的线程id
    }
}

state = graph.invoke({},config)
print(state['author'])
print()
print(state['joke'])

states = list(graph.get_state_history(config))

for state in states:
    print(state.next)
    print(state.config['configurable']['checkpoint_id'])
    print()

selected_state = states[1]
print(selected_state.next)
print(selected_state.values)

new_config = graph.update_state(selected_state.config,values={'author': '徐志摩'})
print(new_config)

for chunk in graph.stream(None,new_config,stream_mode='updates'):
    print(chunk)



# print(graph.invoke(None, new_config))









