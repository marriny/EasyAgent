from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()

class InputModel(BaseModel):
    messages:list[HumanMessage]

# 初始化MCP客户端
client = MultiServerMCPClient(
    {
        "mcpServers": {
            "url": "https://mcp.amap.com/mcp?key=f40779249f20c1c194b9c42e01975626",
            "transport": "streamable_http"
        }
    }
)
# 初始化LLM
llm = ChatDeepSeek(
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    api_key=os.environ.get('DeepSeek_API_KEY'),
    model='deepseek-chat',
    temperature=0

)
input_data = InputModel(
    messages=[HumanMessage('指定南川到重庆的驾车路线')]
)
tools = asyncio.run( client.get_tools() )
# print("获取到的工具列表：", tools)  # 检查是否为空或格式正确
# print("工具数量：", len(tools))
agent = create_react_agent(
    model=llm,
    tools=tools
)

response =asyncio.run(agent.invoke(input_data))
print(response['messages'][-1].content)
# 异步获取工具并正确处理
# async def main():
#     # 异步获取工具
#     tools = await client.get_tools()
#     # 创建智能体
#     agent = create_react_agent(
#         model=llm,
#         tools=tools
#     )
#     # 调用智能体（使用正确的输入格式）
#     result = await agent.ainvoke(input_data)
#     print("结果:", result['messages'][-1].content)



# # 运行异步主函数
# if __name__ == "__main__":
#     asyncio.run(main())
