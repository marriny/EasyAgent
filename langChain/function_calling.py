# import requests
# import json
#
# def call_deepseek_with_schema_in_prompt(user_query):
#     # 1. 定义JSON Schema（描述可调用的函数）
#     function_schema = {
#         "type": "object",
#         "properties": {
#             "function_name": {
#                 "type": "string",
#                 "enum": ["get_weather"]  # 仅允许调用get_weather函数
#             },
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "city": {"type": "string", "description": "城市名称，如北京、上海"},
#                     "date": {"type": "string", "description": "日期，格式为YYYY-MM-DD"}
#                 },
#                 "required": ["city", "date"]  # 必传参数
#             }
#         },
#         "required": ["function_name", "parameters"]  # 必须包含的字段
#     }
#
#     # 2. 构建提示词（将Schema嵌入系统提示）
#     system_prompt = f"""
#     你可以调用工具函数解决用户问题，函数格式必须遵守以下JSON Schema：
#     {json.dumps(function_schema, indent=2)}#将 Python 字典（function_schema）转换为格式化的 JSON 字符串
#     若需要调用函数，请用<function_call></function_call>标签包裹JSON格式的调用指令。
#     示例：<function_call>{{"function_name":"get_weather","parameters":{"city":"北京","date":"2023-10-01"}}}</function_call>
#     """
#
#     # 3. 调用DeepSeek API
#     url = "https://api.deepseek.com/v1/chat/completions"  # 假设的API地址
#     headers = {
#         "Content-Type": "application/json",
#         "Authorization": "Bearer YOUR_API_KEY"  # 替换为你的API密钥
#     }
#     data = {
#         "model": "deepseek-chat",
#         "messages": [
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_query}
#         ]
#     }
#
#     response = requests.post(url, json=data, headers=headers)
#     return response.json()
#
# # 测试：查询天气
# result = call_deepseek_with_schema_in_prompt("北京2023年10月1日的天气怎么样？")
# print(json.dumps(result, indent=2))
# import requests
# import json
#
# def call_deepseek_with_schema_in_params(user_query):
#     # 1. 定义JSON Schema（函数描述）
#     functions = [
#         {
#             "name": "get_weather",
#             "description": "查询指定城市和日期的天气",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "city": {"type": "string", "description": "城市名称"},
#                     "date": {"type": "string", "description": "日期，格式YYYY-MM-DD"}
#                 },
#                 "required": ["city", "date"]
#             }
#         }
#     ]
#
#     # 2. 调用API时，通过专用参数传递Schema（假设模型支持functions字段）
#     url = "https://api.deepseek.com/v1/chat/completions"
#     headers = {
#         "Content-Type": "application/json",
#         "Authorization": "Bearer YOUR_API_KEY"
#     }
#     data = {
#         "model": "deepseek-chat",
#         "messages": [{"role": "user", "content": user_query}],
#         "functions": functions,  # 直接传递JSON Schema
#         "function_call": "auto"  # 让模型自动决定是否调用函数
#     }
#
#     response = requests.post(url, json=data, headers=headers)
#     return response.json()
#
# # 测试：查询天气
# result = call_deepseek_with_schema_in_params("上海2023-10-02的天气？")
# print(json.dumps(result, indent=2))
# 当你需要调用的函数有多个参数（如 query_flight(origin: str, destination: str, date: str)），且参数有明确的类型（字符串 / 数字）、格式（如日期格式 YYYY-MM-DD）或必填性要求时；
# 当你使用 DeepSeek 模型与外部工具（如 API、数据库）自动交互时，JSON Schema 可帮助工具端快速解析和校验参数，避免因格式混乱导致调用失败；
# 当你需要兼容主流框架（如 LangChain、LlamaIndex）时，这些框架通常依赖 JSON Schema 进行函数注册和解析，使用 Schema 能更好地适配生态。





#以下是自定义工具，然后绑定到大模型上
# from langchain.tools import Tool
# from langchain_deepseek import ChatDeepSeek
# from langchain.agents import initialize_agent, AgentType
# import os
# from dotenv import load_dotenv
# from langchain_core.tools import StructuredTool
#
# from pydantic import BaseModel, Field #BaseModel是一个用于生成args_schema的基类 手动定义args_schema
#
# load_dotenv()
#
# # 工具函数1：查询天气
# def get_weather(city: str) -> str:
#     """查询指定城市的天气情况"""
#     # 实际应用中可替换为真实API调用（如和风天气API）
#     mock_weather = {
#         "北京": "晴，25℃，微风",
#         "上海": "多云，23℃，东风3级",
#         "广州": "雷阵雨，28℃，南风2级"
#     }
#     return f"{city}的天气：{mock_weather.get(city, '暂未获取到数据')}"
#
# # 工具函数2：加法计算
# def calculate_add(a: int, b: int) -> str:
#     return f"{a} + {b} = {a + b}"
#
# # # 用 from_function 方法创建 StructuredTool（自动生成 args_schema）
# # calculate_tool = StructuredTool.from_function(
# #     func=calculate_add,
# #     name="CalculateAdd",
# #     description="计算两个整数的和，需要传入参数 a（第一个整数）和 b（第二个整数）"
# # )
# #
# weather_tool = Tool(
#     name="GetWeather",
#     func=get_weather,
#     description="查询指定城市的天气，参数为城市名称（字符串）"
# )
#
# class GenerateCalculateInput(BaseModel):
#     a : int = Field(description='用于计算两个整数，需要传入的参数a(第一个整数)')
#     b : int = Field(description='用于计算两个整数，需要传入的参数b(第二个整数)')
#
# calculate_tool = StructuredTool(
#     name="CalculateAdd",
#     description='计算两个整数和',
#     func=calculate_add,
#     args_schema=GenerateCalculateInput
# )
#
# # 用LangChain的Tool类包装函数（必须包含name和description）
# tools = [calculate_tool,weather_tool]
#
# llm = ChatDeepSeek(model='deepseek-chat',temperature=0,api_key=os.getenv('DeepSeek_API_KEY'),base_url=os.getenv('DEEPSEEK_BASE_URL'))
#
# agent = initialize_agent(
#     tools=tools,
#     llm=llm,
#     agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True
# )
#
# # 测试1：需要调用天气查询函数
# result1 = agent.invoke("北京今天的天气怎么样？")
# print("结果1：", result1)
#
# # 测试2：需要调用加法计算函数
# result2 = agent.invoke("3加5等于多少？")
# print("结果2：", result2)
#
# # 测试3：不需要调用函数（直接回答）
# result3 = agent.invoke("介绍一下人工智能的定义")
# print("结果3：", result3)


#以下是使用#tool
import datetime
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
from langchain.agents import create_react_agent,AgentExecutor
from langchain_deepseek import ChatDeepSeek
from langchain import hub  # 用于获取新版提示词模板


load_dotenv()
llm = ChatDeepSeek(
    model='deepseek-chat',
    api_key=os.environ.get('DeepSeek_API_KEY'),
    base_url=os.environ.get('DEEPSEEK_BASE_URL'),
    temperature=0
)

@tool
def get_current_date():
    """获取当前时间"""
    return datetime.datetime.today().strftime('%Y-%m-%d')

llm_with_tool = llm.bind_tools([get_current_date])

tools = [get_current_date]

prompt = hub.pull('hwchase17/react')

react_agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent=react_agent,
    verbose=True,
    handle_parsing_errors=True,
    tools=tools
)
result = agent_executor.invoke({'input':'今天是几号？'})
print(result)

















