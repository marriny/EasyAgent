# Please install OpenAI SDK first: `pip3 install openai`
from langchain_deepseek import ChatDeepSeek
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
# from langchain_openai import OpenAI

# #访问接口进行身份验证
# client = OpenAI(api_key=os.getenv("DeepSeek_API_KEY"), base_url="https://api.deepseek.com")
#
# #对话补全类型
# # #发生请求
# response = client.chat.completions.create(
#     model="deepseek-chat",
#     response_format={'type': 'json_object'},
#     messages=[
#         {"role": "system", "content": "你是一个帮助用户了解鲜花信息的智能助手，并且能够输出JSON格式的内容"}, #回复性格
#         {"role": "user", "content": "生日送什么鲜花最好"},
#         {'role': 'assistant', 'content':'玫瑰花是生日礼物的热门选择'},
#         {'role': 'user', 'content':'送货需要多长时间?'}
#     ],
#     stream=False,
#     temperature=0
# )
#
# print(response.choices[0].message.content)
#
#
# print(client.models.list())

llm = ChatDeepSeek(model='deepseek-chat', api_key=os.getenv("DeepSeek_API_KEY"), base_url=os.getenv('DEEPSEEK_BASE_URL'))
result = llm.invoke(
    [
        {"role": "system", "content": "你是一个帮助用户了解鲜花信息的智能助手，并且能够输出JSON格式的内容"}, #回复性格
        {"role": "user", "content": "生日送什么鲜花最好"},
    ]
)
print(result)