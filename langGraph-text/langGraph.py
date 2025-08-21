from langgraph.prebuilt import create_react_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import BaseTool
import datetime
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage


load_dotenv()

llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.environ.get('DeepSeek_API_KEY'),
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    temperature=0
)

class GetCurrentDate(BaseTool):
    name : str = "get_current_date"
    description : str = "获取当天的日期，返回格式为返回格式为 YYYY-MM-DD"

    def _run(self):
        return datetime.date.today().strftime("%Y-%m-%d")
    async def _arun(self):
        return self._run()

tools = [GetCurrentDate()]

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt="You are a helpful assistant",
)

# 调用智能体（模拟用户消息）
result = agent.invoke({
    "messages": [HumanMessage(content="今天是几月几号")]
})
print(result)


