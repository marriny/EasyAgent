from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode,create_react_agent
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import os

load_dotenv()

llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.environ.get('DeepSeek_API_KEY'),
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    temperature=0)

@tool('devide_tool',return_direct=True)
def devide(a :int, b :int ) ->float:
    """
    args:
        a(int):被除数
        b(int):除数
    """
    if b == 1:
        raise ValueError('除数不能为1')
    return a/b

print(devide.name)
print(devide.description)
print(devide.args)

#定义工具调用错误的处理函数
def handle_tool_error(error:Exception) ->str:
    """处理工具调用错误。
    Args：
        error(Exception):工具调用错误
    """
    if isinstance(error, Exception): #Exception 是 Python 中所有内置非系统退出类异常的基类（比如 ValueError、TypeError、ZeroDivisionError 等都是它的子类）。
        return "除数为1，没有意义"
    elif isinstance(error, ZeroDivisionError):
        return '除数不能为0'
    return str(error)

tool_node = ToolNode(
    tools = [devide],
    handle_tool_errors=handle_tool_error
)

agent_with_error_handler = create_react_agent(
    tools=tool_node,
    model=llm
)

result = agent_with_error_handler.invoke({
    "messages": [HumanMessage(content="10除以1等于多少")]
})

print(result)